import sys, json, time, numpy as np, pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from fastens import *
from scipy.stats import t as tdist
R = sys.argv[1]; NS = int(sys.argv[2]); out = sys.argv[3]
D = load(R)
n = len(D["ids"]); strata = np.array([f"{s}|{f}" for s, f in zip(D["system"], D["fault"])])
rand = {k: np.minimum(k, D["NSVC"]) / D["NSVC"] for k in (1, 3, 5)}
rows = []; t0 = time.time()
for seed in range(NS):
    rng = np.random.default_rng(1000 + seed); te_mask = np.zeros(n, bool)
    for s in np.unique(strata):                       # stratified 70/30 by system x fault
        idx = np.where(strata == s)[0]; rng.shuffle(idx); te_mask[idx[:round(0.3 * len(idx))]] = True
    tr, te = np.where(~te_mask)[0], np.where(te_mask)[0]
    single_tr = {a: avg5(D["SINGLE"][tr, i]) for i, a in enumerate(ALGOS)}
    best = max(single_tr, key=single_tr.get)          # best single algorithm chosen on the training part
    wf = fit_fixed(D, tr, seed=seed); tab = fit_conditional(D, tr, seed=seed)
    ranks = {a: D["SINGLE"][te, i] for i, a in enumerate(ALGOS)}
    ranks["best_single"] = ranks[best]
    ranks["fixed"] = wrrf_rank(D, te, np.tile(wf, (len(te), 1)))
    ranks["conditional"] = apply_conditional(D, te, tab)
    ranks["borda"] = borda_rank(D, te)
    for sysname in ("ALL", "OB", "SS", "TT"):
        m = np.ones(len(te), bool) if sysname == "ALL" else (D["system"][te] == sysname)
        r = {"split": seed, "system": sysname, "n": int(m.sum()), "best_single_name": best,
             **{f"w_fixed_{a}": wf[i] for i, a in enumerate(ALGOS)}}
        for name, rk in ranks.items():
            for k in (1, 3, 5): r[f"{name}@{k}"] = (rk[m] <= k).mean()
            r[f"{name}_avg5"] = avg5(rk[m])
        for k in (1, 3, 5): r[f"random@{k}"] = rand[k][te][m].mean()
        rows.append(r)
    if seed % 10 == 9: print(f"{seed+1} splits, {time.time()-t0:.0f}s", flush=True)
df = pd.DataFrame(rows); df.to_csv(out, index=False)

def nb_test(diff, n_tr, n_te):
    """Nadeau-Bengio corrected resampled t-test for repeated random splits."""
    J = len(diff); m = diff.mean(); v = diff.var(ddof=1)
    tstat = m / np.sqrt((1 / J + n_te / n_tr) * v)
    return m, 2 * tdist.sf(abs(tstat), J - 1)

for sysname in ("ALL", "TT", "OB", "SS"):
    s = df[df.system == sysname]
    print(f"\n===== {sysname}: {NS} splits, test part n≈{int(s.n.mean())}")
    for name in ("random", "pc", "lingam", "granger", "best_single", "fixed", "conditional", "borda"):
        cells = []
        for k in (1, 3, 5):
            v = s[f"{name}@{k}"]; cells.append(f"AC@{k} {v.mean():.3f}±{v.std(ddof=1):.3f}")
        if name != "random": cells.append(f"Avg@5 {s[f'{name}_avg5'].mean():.3f}")
        print(f"  {name:12s} " + "  ".join(cells))
    print("  -- ensemble minus best single (chosen on training part); Nadeau-Bengio corrected t-test")
    for name in ("fixed", "conditional", "borda"):
        for met in ("@1", "@5", "_avg5"):
            d = (s[f"{name}{met}"] - s[f"best_single{met}"]).to_numpy()
            m, p = nb_test(d, 0.7 * 645, 0.3 * 645)
            print(f"     {name:11s} {met:6s} mean diff {m:+.3f}  wins in {np.mean(d>0)*100:4.0f}% of splits, ties {np.mean(d==0)*100:3.0f}%  p={p:.3f}")
    d = (s["best_single@5"] - s["random@5"]).to_numpy(); m, p = nb_test(d, 0.7 * 645, 0.3 * 645)
    print(f"  best single vs random AC@5: {m:+.3f} p={p:.3f};  best single chosen: {s.best_single_name.value_counts().to_dict()}")
print("\nFixed weights across splits (mean, min, max):", {a: (round(df[f'w_fixed_{a}'].mean(), 2), round(df[f'w_fixed_{a}'].min(), 2), round(df[f'w_fixed_{a}'].max(), 2)) for a in ALGOS})
