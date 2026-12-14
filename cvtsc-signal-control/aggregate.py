import json, glob, collections, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = []
for f in glob.glob("results/*.json"):
    j = json.load(open(f)); a = j["args"]
    rows.append({"method": a["method"], "pen": a["pen"], "demand": a["demand"], "seed": a["seed"], **j["mean"]})
df = pd.DataFrame(rows); os.makedirs("figs", exist_ok=True)
df.to_csv("all_runs.csv", index=False)
M = ["avg_wait", "avg_queue", "avg_travel", "throughput"]
g = df.groupby(["demand", "method", "pen"])[M].agg(["mean", "std", "count"])
g.to_csv("summary.csv")
print(g[[("avg_wait", "mean"), ("avg_wait", "std"), ("avg_wait", "count")]].round(2).to_string())

# main figure: avg waiting time vs penetration per demand
for dm in df.demand.unique():
    d = df[df.demand == dm]; plt.figure(figsize=(4.2, 3))
    for m, lab in [("dqn_cv", "DQN, CV-only"), ("dqn_asym", "DQN, CV + asymmetric")]:
        s = d[d.method == m].groupby("pen")["avg_wait"].agg(["mean", "std"])
        plt.errorbar(s.index * 100, s["mean"], s["std"], marker="o", capsize=3, label=lab)
    for m, lab, ls in [("dqn_full", "DQN, full obs", "-"), ("mp", "Max-Pressure (full)", "--"), ("fixed", "Fixed-time", ":")]:
        s = d[d.method == m]["avg_wait"]
        if len(s): plt.axhline(s.mean(), ls=ls, c="k", lw=1, label=lab)
    plt.xlabel("CV penetration (%)"); plt.ylabel("Avg waiting time (s)"); plt.title(f"{dm} demand"); plt.legend(fontsize=6)
    plt.tight_layout(); plt.savefig(f"figs/wait_vs_pen_{dm}.pdf"); plt.close()
