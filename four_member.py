"""
After the Colab/Kaggle re-run: repeat the 100-split analysis with FOUR members
(PC, LiNGAM, Granger, BARO), for the original and the reversed graph ranking.

Run from the repository root:
  python scripts/exploratory/four_member.py --raw-dir results/raw_v2 --variant reversed --splits 100

Prints, for each method, mean AC@k over the splits and its difference from the best
single member (chosen on the 70% part), with the Nadeau-Bengio corrected t-test and a
Holm correction across all comparisons printed. Exploratory: the test set of the thesis
was already used, so these results cannot be confirmatory.
"""
import argparse, os, sys, time
import numpy as np, pandas as pd
from scipy.stats import t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastens import load, avg5, wrrf_rank, borda_rank, fit_fixed, fit_group_conditional

ap = argparse.ArgumentParser()
ap.add_argument("--raw-dir", default="results/raw_v2")
ap.add_argument("--variant", choices=("forward", "reversed"), default="reversed")
ap.add_argument("--algos", default="pc,lingam,granger,baro")
ap.add_argument("--splits", type=int, default=100)
a = ap.parse_args()
ALG = tuple(a.algos.split(","))
D = load(".", prefix=a.raw_dir, key=f"ranked_services_{a.variant}", algos=ALG)
n = len(D["ids"]); print(f"{n} cases, members {ALG}, ranking variant '{a.variant}'")
strata = np.array([f"{s}|{f}" for s, f in zip(D["system"], D["fault"])]); SYS = ["OB", "SS", "TT"]
rows = []; t0 = time.time()
for seed in range(a.splits):
    rng = np.random.default_rng(1000 + seed); te_m = np.zeros(n, bool)
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]; rng.shuffle(idx); te_m[idx[:round(0.3 * len(idx))]] = True
    tr, te = np.where(~te_m)[0], np.where(te_m)[0]; st = D["system"][te]
    g = {i: avg5(D["SINGLE"][tr, i]) for i in range(len(ALG))}; gb = max(g, key=g.get)
    sb = {}
    for s in SYS:
        m = D["system"][tr] == s; sc = {i: avg5(D["SINGLE"][tr[m], i]) for i in range(len(ALG))}; sb[s] = max(sc, key=sc.get)
    wf = fit_fixed(D, tr, seed=seed); tab = fit_group_conditional(D, tr, D["system"], SYS, seed=seed)
    rk = {**{al: D["SINGLE"][te, i] for i, al in enumerate(ALG)},
          "best_single": D["SINGLE"][te, gb],
          "best_single_per_system": np.array([D["SINGLE"][j, sb[s]] for j, s in zip(te, st)]),
          "fixed": wrrf_rank(D, te, np.tile(wf, (len(te), 1))),
          "borda": borda_rank(D, te),
          "system_conditional": wrrf_rank(D, te, tab[[SYS.index(s) for s in st]])}
    r = {"split": seed, "best_single_name": ALG[gb], **{f"w_fixed_{al}": wf[i] for i, al in enumerate(ALG)}}
    for name, x in rk.items():
        for k in (1, 3, 5): r[f"{name}@{k}"] = (x <= k).mean()
        r[f"{name}_avg5"] = avg5(x)
    for k in (1, 3, 5): r[f"random@{k}"] = (np.minimum(k, D["NSVC"][te]) / D["NSVC"][te]).mean()
    rows.append(r)
    if seed % 20 == 19: print(f"  {seed + 1} splits, {time.time() - t0:.0f}s", flush=True)
df = pd.DataFrame(rows); out = f"four_member_{a.variant}.csv"; df.to_csv(out, index=False)

def nb(d):
    J = len(d); m = d.mean(); v = d.var(ddof=1)
    if v == 0: return m, 1.0
    return m, 2 * tdist.sf(abs(m / np.sqrt((1 / J + 0.3 / 0.7) * v)), J - 1)

names = list(ALG) + ["best_single", "best_single_per_system", "fixed", "borda", "system_conditional"]
print("\nMean over splits (± SD):")
for nm in names + ["random"]:
    print(f"  {nm:24s}", "  ".join(f"AC@{k} {df[f'{nm}@{k}'].mean():.3f}±{df[f'{nm}@{k}'].std(ddof=1):.3f}" for k in (1, 3, 5)),
          "" if nm == "random" else f"Avg@5 {df[nm + '_avg5'].mean():.3f}")
tests = []
for nm in ["fixed", "borda", "system_conditional", "best_single_per_system"]:
    for met in ("@5", "_avg5"):
        tests.append((f"{nm} - best_single {met}", *nb((df[nm + met] - df["best_single" + met]).to_numpy()), np.mean(df[nm + met] > df["best_single" + met])))
for nm in ["best_single", "fixed", "borda", "system_conditional"]:
    tests.append((f"{nm} - random @5", *nb((df[nm + "@5"] - df["random@5"]).to_numpy()), np.mean(df[nm + "@5"] > df["random@5"])))
ps = np.array([t[2] for t in tests]); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
for r_, i in enumerate(o): run = max(run, min(1, (len(ps) - r_) * ps[i])); adj[i] = run
print("\nComparisons (corrected resampled t-test; Holm across all lines):")
for (lab, m, p, w), h in zip(tests, adj):
    print(f"  {lab:40s} {m:+.3f}  better in {w * 100:3.0f}% of splits  p={p:.3f}  Holm p={h:.3f}")
print("\nFixed weights (mean):", {al: round(df[f'w_fixed_{al}'].mean(), 2) for al in ALG},
      "| best single chosen:", df.best_single_name.value_counts().to_dict(), f"\nsaved to {out}")
