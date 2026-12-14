"""Single-intersection SUMO environment (libsumo) with connected-vehicle (CV) observability.

Observation modes
  full : all vehicles visible (upper bound)
  cv   : only vehicles marked as CV are visible
`info["full_obs"]` always carries the all-vehicle observation (used by the asymmetric critic).
Reward is always computed from ALL vehicles (ground truth), regardless of observation mode.
"""
import os, sys, tempfile, itertools
import numpy as np

os.environ.setdefault("LIBSUMO_AS_TRACI", "0")
import libsumo as traci

HERE = os.path.dirname(os.path.abspath(__file__))
NET = os.path.join(HERE, "net", "one.net.xml")
IN = ["top0A0", "bottom0A0", "left0A0", "right0A0"]
OUT = {"top0A0": ["A0bottom0", "A0left0", "A0right0"], "bottom0A0": ["A0top0", "A0right0", "A0left0"],
       "left0A0": ["A0right0", "A0bottom0", "A0top0"], "right0A0": ["A0left0", "A0top0", "A0bottom0"]}
# straight exit is first; the two others are the turns
NS_IN, EW_IN = (0, 1), (2, 3)
LANE_CAP = 40.0  # 300 m / 7.5 m

# demand levels: mean veh/h per approach, and a time profile (NS multiplier, EW multiplier) per 600 s block
DEMAND = {"low": 250.0, "med": 400.0, "high": 475.0}
PROFILE = [(1.4, 0.6), (1.0, 1.0), (0.6, 1.4)]
TURN_P = 0.2  # total turning probability (split evenly left/right)


def gen_routes(path, demand, pen, seed, horizon=1800):
    rng = np.random.default_rng(seed)
    base = DEMAND[demand]
    veh = []
    for a, inc in enumerate(IN):
        for blk, (mns, mew) in enumerate(PROFILE):
            rate = base * (mns if a in NS_IN else mew) / 3600.0
            t = blk * 600.0
            while True:
                t += rng.exponential(1.0 / rate)
                if t >= (blk + 1) * 600.0 or t >= horizon:
                    break
                u = rng.random()
                out = OUT[inc][0] if u > TURN_P else OUT[inc][1 + int(rng.random() < 0.5)]
                veh.append((t, inc, out, "cv" if rng.random() < pen else "hv"))
    veh.sort()
    with open(path, "w") as f:
        f.write('<routes>\n<vType id="hv" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" maxSpeed="13.9"/>\n'
                '<vType id="cv" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" maxSpeed="13.9"/>\n')
        for i, (t, a, b, ty) in enumerate(veh):
            f.write(f'<vehicle id="v{i}" type="{ty}" depart="{t:.2f}" departSpeed="max">'
                    f'<route edges="{a} {b}"/></vehicle>\n')
        f.write("</routes>\n")
    return len(veh)


class IntersectionEnv:
    obs_dim = 11
    n_actions = 2

    def __init__(self, demand="med", pen=1.0, obs_mode="full", horizon=1800, delta=5,
                 yellow=3, min_green=5, max_green=40, label="env"):
        self.demand, self.pen, self.obs_mode = demand, pen, obs_mode
        self.horizon, self.delta, self.yellow = horizon, delta, yellow
        self.min_green, self.max_green = min_green, max_green
        self.tmp = tempfile.mkdtemp(prefix="cvtsc_")
        self.label = label
        self.started = False

    # ---------- episode control ----------
    def reset(self, seed):
        rou = os.path.join(self.tmp, f"r{seed}.rou.xml")
        self.n_veh = gen_routes(rou, self.demand, self.pen if self.obs_mode == "cv" else self.pen, seed, self.horizon)
        args = ["sumo", "-n", NET, "-r", rou, "--seed", str(seed), "--no-warnings", "true",
                "--time-to-teleport", "-1", "--no-step-log", "true", "--step-length", "1"]
        if self.started:
            traci.load(args[1:])
        else:
            traci.start(args)
            self.started = True
        os.remove(rou)
        traci.trafficlight.setProgram("A0", "0")
        self.g, self.green_t, self.t = 0, 0, 0
        self._set_green(0)
        self.depart, self.arrive = {}, {}
        self.halt_sum = 0.0  # vehicle-seconds halted
        self.queue_trace = []
        self.n_arrived = 0
        self.cv_ids = set()
        self._advance(1)
        return self._obs()

    def _set_green(self, g):
        traci.trafficlight.setPhase("A0", 0 if g == 0 else 2)
        traci.trafficlight.setPhaseDuration("A0", 1e5)

    def _advance(self, sec):
        r = 0.0
        for _ in range(sec):
            traci.simulation.step() if hasattr(traci.simulation, "step") else traci.simulationStep()
            self.t += 1
            for v in traci.simulation.getDepartedIDList():
                self.depart[v] = self.t
                if traci.vehicle.getTypeID(v) == "cv":
                    self.cv_ids.add(v)
            for v in traci.simulation.getArrivedIDList():
                self.arrive[v] = self.t
            h = sum(traci.lane.getLastStepHaltingNumber(e + "_0") for e in IN)
            self.halt_sum += h
            self.queue_trace.append(h)
            r -= h
        return r / sec / 10.0  # mean halted vehicles per second, scaled

    # ---------- observation ----------
    def _lane_stats(self, e, cv_only):
        lane = e + "_0"
        if not cv_only:
            return traci.lane.getLastStepVehicleNumber(lane), traci.lane.getLastStepHaltingNumber(lane)
        n = h = 0
        for v in traci.lane.getLastStepVehicleIDs(lane):
            if v in self.cv_ids:
                n += 1
                if traci.vehicle.getSpeed(v) < 0.1:
                    h += 1
        return n, h

    def _vec(self, cv_only):
        x = []
        for e in IN:
            n, h = self._lane_stats(e, cv_only)
            x += [n / LANE_CAP, h / LANE_CAP]
        x += [1.0 if self.g == 0 else 0.0, 1.0 if self.g == 1 else 0.0, min(self.green_t, self.max_green) / self.max_green]
        return np.array(x, dtype=np.float32)

    def _obs(self):
        self.last_full = self._vec(False)
        self.last_cv = self._vec(True) if self.obs_mode == "cv" else self.last_full
        return self.last_cv

    # ---------- step ----------
    def step(self, action):
        if self.green_t >= self.max_green:
            action = 1 - self.g
        elif self.green_t < self.min_green:
            action = self.g
        r = 0.0
        if action != self.g:
            traci.trafficlight.setPhase("A0", 1 if self.g == 0 else 3)
            traci.trafficlight.setPhaseDuration("A0", 1e5)
            r += self._advance(self.yellow) * self.yellow / self.delta
            self.g = action
            self.green_t = 0
            self._set_green(self.g)
        r += self._advance(self.delta)
        self.green_t += self.delta
        done = self.t >= self.horizon
        obs = self._obs()
        return obs, r, done, {"full_obs": self.last_full}

    # ---------- metrics ----------
    def metrics(self):
        end = self.t
        tt = [self.arrive.get(v, end) - d for v, d in self.depart.items()]
        n_dep = max(len(self.depart), 1)
        return {"avg_wait": self.halt_sum / n_dep, "avg_queue": float(np.mean(self.queue_trace)),
                "avg_travel": float(np.mean(tt)) if tt else 0.0, "throughput": len(self.arrive),
                "departed": len(self.depart), "generated": self.n_veh}

    def close(self):
        if self.started:
            traci.close()
            self.started = False
