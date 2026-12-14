"""Train one (method, penetration, demand, seed) configuration and evaluate on shared test seeds.
Usage: python run_experiment.py --method a2c_asym --pen 0.3 --demand med --seed 0 --episodes 200
Methods: fixed, mp, mp_cv, a2c_full, a2c_cv, a2c_asym, dqn_full, dqn_cv
Output: results/<method>_p<pen>_<demand>_s<seed>.json  (skipped if exists)
"""
import argparse, json, os, time
import numpy as np, torch
torch.set_num_threads(1)
from simenv import IntersectionEnv
from agents import A2C, DQN
from baselines import run_fixed, run_mp

TEST_SEEDS = list(range(1000, 1010))
CURVE_SEEDS = list(range(2000, 2003))


def evaluate(env, agent, seeds):
    ms = []
    for s in seeds:
        o = env.reset(s); done = False
        while not done:
            o, _, done, _ = env.step(agent.act(o, greedy=True))
        ms.append(env.metrics())
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True); ap.add_argument("--pen", type=float, default=1.0)
    ap.add_argument("--demand", default="med"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=200); ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fn = f"{a.out}/{a.method}_p{a.pen:g}_{a.demand}_s{a.seed}.json"
    if os.path.exists(fn):
        print("skip", fn); return
    t0 = time.time()
    kind, _, mode = a.method.partition("_")
    ITER = 3 if mode == "iter" else 1
    if mode == "iter": mode = "asym"
    obs_mode = "cv" if mode in ("cv", "asym") or a.method == "mp_cv" else "full"
    env = IntersectionEnv(demand=a.demand, pen=a.pen, obs_mode=obs_mode)
    curve = []
    if a.method == "fixed":
        res = [run_fixed(env, s) for s in TEST_SEEDS]
    elif kind == "mp":
        res = [run_mp(env, s) for s in TEST_SEEDS]
    else:
        torch.manual_seed(a.seed); np.random.seed(a.seed)
        ag = (A2C if kind == "a2c" else DQN)(mode, seed=a.seed)
        if kind == "dqn": ag.eps = 1.0
        for ep in range(a.episodes * ITER):
            rnd, e = divmod(ep, a.episodes)
            if e == 0 and rnd > 0: ag.reset_student()
            if kind == "dqn": ag.eps = max(0.05, (1.0 if rnd == 0 else 0.3) - e / (0.4 * a.episodes) * (1.0 if rnd == 0 else 0.25))
            o = env.reset(100000 + a.seed * 1000 + ep); done = False; R = 0
            full = env.last_full
            while not done:
                act = ag.act(o)
                o2, r, done, info = env.step(act)
                ag.store(o, full, act, r, done); o, full = o2, info["full_obs"]; R += r
                if kind == "dqn" and False: pass
            ag.update()
            if (ep + 1) % 20 == 0 or ep == 0:  # curve over all rounds
                m, _ = evaluate(env, ag, CURVE_SEEDS)
                curve.append({"ep": ep + 1, "train_return": R, **m})
        _, res = evaluate(env, ag, TEST_SEEDS)
    env.close()
    keys = res[0].keys()
    out = {"args": vars(a), "mean": {k: float(np.mean([m[k] for m in res])) for k in keys},
           "per_test_seed": res, "curve": curve, "wall_s": time.time() - t0}
    json.dump(out, open(fn, "w"), indent=1)
    print(fn, {k: round(v, 1) for k, v in out["mean"].items()}, f"{out['wall_s']:.0f}s")

if __name__ == "__main__":
    main()
