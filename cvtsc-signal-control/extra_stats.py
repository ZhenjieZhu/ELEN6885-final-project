"""Extra analysis used in the report (no re-training needed).
1. Holm-corrected p-values for the asym-vs-CV tests (figs/asym_vs_cv_tests.csv, 18 tests) and the
   self-iteration tests (figs/iter_tests.csv, 24 tests).  -> figs/holm_tests.csv
2. Vehicles that never entered the network (generated - departed), per method, from all_runs.csv.
   Their delay is counted neither in avg_wait / avg_travel nor in the reward.  -> figs/table_notins.tex
Run after make_figs.py and test_iter.py.
"""
import numpy as np, pandas as pd


def holm(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p)
    adj = np.empty(n); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (n - k) * p[i])); adj[i] = run
    return adj


a = pd.read_csv("figs/asym_vs_cv_tests.csv"); a["family"] = "asym_vs_cv"; a["p_holm"] = holm(a.p)
it = pd.read_csv("figs/iter_tests.csv"); it["family"] = "iter"; it["p_holm"] = holm(it.p)
out = pd.concat([a, it], ignore_index=True)
out.to_csv("figs/holm_tests.csv", index=False)
print("min Holm-adjusted p:", out.groupby("family").p_holm.min().round(3).to_dict())

d = pd.read_csv("all_runs.csv"); d["notins"] = d.generated - d.departed
rows = {"low": "Low", "med": "Medium", "high": "High"}
L = []
for dm in ["low", "med", "high"]:
    x = d[d.demand == dm]; g = lambda m, p=None: x[(x.method == m) & ((x.pen == p) if p else True)].notins
    ms = lambda s: f"{s.mean():.1f}\\,$\\pm$\\,{s.std():.1f}" if len(s) > 1 else f"{s.mean():.1f}"
    cells = [rows[dm], f"{x.generated.mean():.0f}", ms(g("fixed")), ms(g("mp")), ms(g("dqn_full"))]
    for p in [0.1, 0.3, 0.5]:
        cells += [ms(g("dqn_cv", p)), ms(g("dqn_asym", p))]
    L.append(" & ".join(cells) + " \\\\")
open("figs/table_notins.tex", "w").write("\n".join(L))
print("\n".join(L))
