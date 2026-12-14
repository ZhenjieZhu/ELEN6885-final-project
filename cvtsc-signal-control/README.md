# Traffic signal control with partially observable connected-vehicle (CV) data

Small-scale study (ELEN E6885 final project) of how RL signal control degrades when only a fraction of
vehicles are connected, and whether *asymmetric training* (privileged full observation at training time,
CV-only at execution) recovers some of the loss. Inspired by CVLight (Transp. Res. C, 2022); this is an
independent re-implementation of the idea at small scale, **not** a reproduction of that paper.

## Setup
- Simulator: SUMO (libsumo), single 4-approach intersection, 1 lane/approach, 300 m arms, 2 phases, yellow 3 s,
  min green 5 s, max green 40 s, decision every 5 s, 1800 s episodes, time-varying demand (NS-heavy -> balanced -> EW-heavy).
- Demand levels (veh/h/approach, mean): low 250, med 400, high 475. CV marking: each vehicle is a CV w.p. p (10/30/50 %).
- Controllers: fixed-time, queue-based Max-Pressure (full / CV-only), DQN (full obs, CV-only, CV + asymmetric teacher),
  A2C (full / CV-only / CV + asymmetric critic) as an algorithm ablation (medium demand only),
  and a supplementary self-iterated asymmetric DQN (`dqn_iter`: 3 rounds, student re-initialised each round).
- Reward is always computed from all vehicles. Metrics: avg waiting time, avg queue, avg travel time, throughput.
- Each run: train 200 episodes (fresh random demand seed per episode), evaluate greedy policy on 10 fixed test seeds
  shared by all methods; repeated over 10 (DQN) / 5 (A2C) independent training seeds.

## Reproduce
```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.10-3.12
pip install -r requirements.txt
bash run_all.sh        # runs all 320 jobs in parallel (resumable), then aggregate.py -> all_runs.csv, summary.csv
python make_figs.py    # figures and LaTeX tables in figs/, asym-vs-CV Welch tests
python test_iter.py    # self-iteration Welch tests -> figs/iter_tests.csv
python extra_stats.py  # Holm-corrected p-values (figs/holm_tests.csv), vehicles never inserted (figs/table_notins.tex)
```
Single run: `python run_experiment.py --method dqn_asym --pen 0.3 --demand med --seed 0 --episodes 200`

`results/` already contains every finished run (one JSON each), so `aggregate.py`, `make_figs.py` and
`test_iter.py` can be run directly without re-training. Runtime: about 35 s per DQN run, about 2 min per `dqn_iter` run
(Apple M4 Pro / cloud CPU, no GPU needed).

## Layout
- `simenv.py` environment (SUMO), `baselines.py` fixed-time and Max-Pressure, `agents.py` DQN / A2C,
  `run_experiment.py` one run, `make_jobs.py` the job list, `aggregate.py` / `make_figs.py` / `test_iter.py` analysis.
- `results/` per-run JSON, `all_runs.csv` one row per run, `summary.csv` means, `figs/` figures, tables, test outputs.
- `results_oversat550/`: earlier high-demand runs at 550 veh/h. That level was oversaturated (about 11% of vehicles could not
  enter), which produced a spurious asymmetric-training advantage in waiting time. They are kept as evidence only and are not
  used in the report. The final high demand is 475 veh/h.

## Notes
- Fixed-time baseline: 30 s alternating phases. An earlier version had a bug (never switched back), fixed before the final runs.
- Significance tests are Welch t-tests, uncorrected for multiple comparisons.
- Single intersection only. This is not a reproduction of CVLight; numbers are not comparable with that paper.
- Third-party: SUMO (EPL-2.0), PyTorch, NumPy, pandas, SciPy, Matplotlib.
