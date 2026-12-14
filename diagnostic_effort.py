"""
Diagnostic effort (Section 6.6.3, Table 6.24): number of services an engineer checks, in the
order a method suggests, before reaching the true root cause; random checking needs (n+1)/2.
Run from the repository root:  python scripts/exploratory/diagnostic_effort.py
"""
import os, sys
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastens import load, avg5

D = load("."); n = len(D["ids"])
R = np.minimum(D["SINGLE"], D["NSVC"][:, None]).astype(float); RND = (D["NSVC"] + 1) / 2
test = set(open("data/splits/combined_test_ids.txt").read().split()); te = np.array([c in test for c in D["ids"]])
print("Original test set: mean services checked")
for s in ("OB", "SS", "TT"):
    m = te & (D["system"] == s)
    print(f"  {s}: random {RND[m].mean():.1f} | " + " | ".join(f"{a} {R[m, i].mean():.1f}" for i, a in enumerate(("pc", "lingam", "granger"))))
m = te & (D["system"] == "TT")
print(f"  TT Granger vs random: {100 * (1 - R[m, 2].mean() / RND[m].mean()):.0f}% fewer, Wilcoxon p={wilcoxon(R[m, 2] - RND[m]).pvalue:.2g}")
strata = np.array([f"{a}|{b}" for a, b in zip(D["system"], D["fault"])]); res = {k: [] for k in ("OB", "SS", "TT", "ALL_system", "ALL_global")}
for seed in range(100):
    rng = np.random.default_rng(1000 + seed); tm = np.zeros(n, bool)
    for st in np.unique(strata):
        idx = np.where(strata == st)[0]; rng.shuffle(idx); tm[idx[:round(0.3 * len(idx))]] = True
    tr, ts = np.where(~tm)[0], np.where(tm)[0]
    best = lambda idx: max(range(3), key=lambda i: avg5(D["SINGLE"][idx, i]))
    picks = []
    for s in ("OB", "SS", "TT"):
        b = best(tr[D["system"][tr] == s]); mt = ts[D["system"][ts] == s]
        res[s].append(1 - R[mt, b].mean() / RND[mt].mean()); picks.append(R[mt, b])
    res["ALL_system"].append(1 - np.concatenate(picks).mean() / RND[ts].mean())
    res["ALL_global"].append(1 - R[ts, best(tr)].mean() / RND[ts].mean())
print("\n100 splits: reduction in services checked against random (mean, 5th-95th percentile)")
for k, v in res.items():
    v = np.array(v); print(f"  {k:11s} {100 * v.mean():4.0f}%  ({100 * np.quantile(v, .05):.0f}% to {100 * np.quantile(v, .95):.0f}%)")
