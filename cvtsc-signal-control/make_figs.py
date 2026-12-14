import json, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
C = {"dqn_cv": "#D55E00", "dqn_asym": "#0072B2", "dqn_full": "#009E73", "mp": "#555555", "fixed": "#999999"}
df = pd.read_csv("all_runs.csv")
rows = {"low": "Low", "med": "Medium", "high": "High"}

# Fig 1: waiting time (top) and travel time (bottom) vs penetration
fig, ax = plt.subplots(2, 3, figsize=(7.0, 3.6), sharex=True)
for r, (met, yl) in enumerate([("avg_wait", "Avg. waiting time (s)"), ("avg_travel", "Avg. travel time (s)")]):
    for a_, dm in zip(ax[r], ["low", "med", "high"]):
        d = df[df.demand == dm]
        for m, lab in [("dqn_cv", "DQN, CV-only"), ("dqn_asym", "DQN, CV + asym. teacher")]:
            s_ = d[d.method == m].groupby("pen")[met].agg(["mean", "std"])
            a_.errorbar(s_.index * 100, s_["mean"], s_["std"], marker="o", ms=3, capsize=2, lw=1, color=C[m], label=lab)
        for m, lab, ls in [("dqn_full", "DQN, all vehicles", "-"), ("mp", "Max-Pressure (all vehicles)", "--")]:
            a_.axhline(d[d.method == m][met].mean(), ls=ls, color=C[m], lw=1, label=lab)
        if r == 0: a_.set_title(f"{rows[dm]} demand")
        if r == 1: a_.set_xlabel("CV penetration (%)"); a_.set_xticks([10, 30, 50])
    ax[r][0].set_ylabel(yl)
h, l = ax[0][0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=6.5)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig("figs/fig_wait_vs_pen.pdf"); plt.close()

# Fig 2: learning curves
def curves(m, p, dm):
    out = []
    for f in glob.glob(f"results/{m}_p{p:g}_{dm}_s*.json"):
        c = json.load(open(f))["curve"]; out.append([x["avg_wait"] for x in c]); ep = [x["ep"] for x in c]
    return np.array(ep), np.array(out)
fig, ax = plt.subplots(1, 2, figsize=(3.4, 2.0))
for a, dm in zip(ax, ["med", "high"]):
    for m, p, lab in [("dqn_full", 1, "all vehicles"), ("dqn_cv", 0.1, "CV-only (10%)"), ("dqn_asym", 0.1, "asym. (10%)")]:
        ep, y = curves(m, p, dm); mu, sd = y.mean(0), y.std(0)
        a.plot(ep[1:], mu[1:], color=C[m], lw=1, label=lab); a.fill_between(ep[1:], (mu - sd)[1:], (mu + sd)[1:], color=C[m], alpha=0.15, lw=0)
    a.set_title(f"{rows[dm]} demand"); a.set_xlabel("Training episode")
    a.set_ylim(top=60 if dm == "high" else 40)
ax[0].set_ylabel("Avg. waiting time (s)"); ax[1].legend(fontsize=5.5, frameon=False)
fig.tight_layout(); fig.savefig("figs/fig_curves.pdf"); plt.close()

# LaTeX table: mean ± std, avg waiting time
def ms(sel): return f"{sel.mean():.1f}\\,$\\pm$\\,{sel.std():.1f}" if len(sel) > 1 else f"{sel.mean():.1f}"
L = []
for dm in ["low", "med", "high"]:
    d = df[df.demand == dm]; g = lambda m, p=None: d[(d.method == m) & ((d.pen == p) if p else True)].avg_wait
    cells = [rows[dm], f"{g('fixed').mean():.1f}", f"{g('mp').mean():.1f}", ms(g("dqn_full"))]
    for p in [0.1, 0.3, 0.5]:
        a, c = g("dqn_asym", p), g("dqn_cv", p); pv = stats.ttest_ind(a, c, equal_var=False).pvalue
        cb = ms(c); ab = ms(a)
        if pv < 0.05: (ab := "\\textbf{" + ab + "}") if a.mean() < c.mean() else (cb := "\\textbf{" + cb + "}")
        cells += [cb, ab]
    L.append(" & ".join(cells) + " \\\\")
open("figs/table_main.tex", "w").write("\n".join(L))
print("\n".join(L))

for met, fn in [("avg_travel", "table_travel.tex"), ("throughput", "table_thr.tex")]:
    L = []
    for dm in ["low", "med", "high"]:
        d = df[df.demand == dm]; g = lambda m, p=None: d[(d.method == m) & ((d.pen == p) if p else True)][met]
        cells = [rows[dm], f"{g('fixed').mean():.1f}", f"{g('mp').mean():.1f}", ms(g("dqn_full"))]
        for p in [0.1, 0.3, 0.5]:
            cells += [ms(g("dqn_cv", p)), ms(g("dqn_asym", p))]
        L.append(" & ".join(cells) + " \\\\")
    open("figs/" + fn, "w").write("\n".join(L))
# significance table
out = []
for dm in ["low", "med", "high"]:
    for p in [0.1, 0.3, 0.5]:
        d = df[(df.demand == dm) & (df.pen == p)]
        for met in ["avg_wait", "avg_travel"]:
            a_, c_ = d[d.method == "dqn_asym"][met], d[d.method == "dqn_cv"][met]
            out.append((dm, p, met, round(a_.mean() - c_.mean(), 2), round(stats.ttest_ind(a_, c_, equal_var=False).pvalue, 3)))
pd.DataFrame(out, columns=["demand", "pen", "metric", "asym_minus_cv", "p"]).to_csv("figs/asym_vs_cv_tests.csv", index=False)
