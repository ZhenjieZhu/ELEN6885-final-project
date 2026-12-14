"""Print the full job list (one `python run_experiment.py ...` argument line per run)."""
PENS = [0.1, 0.3, 0.5]
SEEDS = range(10)
EP = 200
jobs = []
for dm in ["med", "low", "high"]:
    for s in SEEDS:
        jobs.append(f"--method dqn_full --pen 1 --demand {dm} --seed {s} --episodes {EP}")
        for p in PENS:
            for m in ["dqn_cv", "dqn_asym"]:
                jobs.append(f"--method {m} --pen {p} --demand {dm} --seed {s} --episodes {EP}")
    jobs.append(f"--method fixed --pen 1 --demand {dm} --seed 0")
    jobs.append(f"--method mp --pen 1 --demand {dm} --seed 0")
    for p in PENS:
        jobs.append(f"--method mp_cv --pen {p} --demand {dm} --seed 0")
for s in range(5):  # algorithm ablation: A2C (CVLight-style actor-critic), medium demand
    jobs.append(f"--method a2c_full --pen 1 --demand med --seed {s} --episodes {EP}")
    for p in PENS:
        for m in ["a2c_cv", "a2c_asym"]:
            jobs.append(f"--method {m} --pen {p} --demand med --seed {s} --episodes {EP}")
for dm in ["med", "high"]:  # supplementary: self-iteration (3 rounds of student re-initialisation)
    for s in range(10):
        for p in PENS:
            jobs.append(f"--method dqn_iter --pen {p} --demand {dm} --seed {s} --episodes {EP}")
print("\n".join(jobs))
