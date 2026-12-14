import numpy as np
from simenv import IntersectionEnv, IN, NS_IN, EW_IN


def run_fixed(env, seed, green=30):
    env.reset(seed)
    done = False
    while not done:
        a = (1 - env.g) if env.green_t >= green else env.g  # alternate phases every `green` seconds
        _, _, done, _ = env.step(a)
    return env.metrics()


def run_mp(env, seed):
    """Queue-based Max-Pressure. With one intersection and exit links, pressure = queue of the phase's approaches."""
    obs = env.reset(seed)
    done = False
    while not done:
        v = env.last_cv  # whatever the env exposes (full or cv-only counts)
        cnt = v[0:8:2]  # per-approach vehicle counts
        ns, ew = cnt[0] + cnt[1], cnt[2] + cnt[3]
        a = 0 if ns >= ew else 1
        obs, _, done, _ = env.step(a)
    return env.metrics()
