"""Welch tests: dqn_iter vs dqn_cv and dqn_asym (med/high demand). Writes figs/iter_tests.csv."""
import pandas as pd
from scipy import stats
d = pd.read_csv("all_runs.csv"); rows = []
for dm in ["med", "high"]:
    for p in [0.1, 0.3, 0.5]:
        for m in ["avg_wait", "avg_travel"]:
            g = lambda k: d[(d.method == k) & (d.demand == dm) & (d.pen == p)][m].values
            it = g("dqn_iter")
            for ref in ["dqn_cv", "dqn_asym"]:
                r = g(ref)
                rows.append(dict(demand=dm, pen=p, metric=m, ref=ref, iter_mean=it.mean(), ref_mean=r.mean(),
                                 p=stats.ttest_ind(it, r, equal_var=False).pvalue))
pd.DataFrame(rows).to_csv("figs/iter_tests.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())
