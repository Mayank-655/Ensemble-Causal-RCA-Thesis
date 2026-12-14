import sys, numpy as np, pandas as pd, time
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from fastens import *
from scipy.stats import t as tdist
D = load(sys.argv[1]); NS = int(sys.argv[2])
n = len(D["ids"]); strata = np.array([f"{s}|{f}" for s, f in zip(D["system"], D["fault"])])
SYS = ["OB", "SS", "TT"]; rows = []; t0 = time.time()
for seed in range(NS):
    rng = np.random.default_rng(1000 + seed); te_mask = np.zeros(n, bool)
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]; rng.shuffle(idx); te_mask[idx[:round(0.3 * len(idx))]] = True
    tr, te = np.where(~te_mask)[0], np.where(te_mask)[0]
    # global best single (as before) and per-system best single, both chosen on the training part
    g = {a: avg5(D["SINGLE"][tr, i]) for i, a in enumerate(ALGOS)}; gbest = ALGOS.index(max(g, key=g.get))
    sys_best = {}
    for s in SYS:
        m = D["system"][tr] == s
        sc = {i: avg5(D["SINGLE"][tr[m], i]) for i in range(3)}; sys_best[s] = max(sc, key=sc.get)
    tab = fit_group_conditional(D, tr, D["system"], SYS, seed=seed)
    st = D["system"][te]
    rk = {"global_best_single": D["SINGLE"][te, gbest],
          "system_best_single": np.array([D["SINGLE"][j, sys_best[s]] for j, s in zip(te, st)]),
          "system_conditional": wrrf_rank(D, te, tab[[SYS.index(s) for s in st]]),
          "borda": borda_rank(D, te)}
    r = {"split": seed, **{f"w_{s}_{a}": tab[i, j] for i, s in enumerate(SYS) for j, a in enumerate(ALGOS)},
         **{f"sysbest_{s}": ALGOS[sys_best[s]] for s in SYS}}
    for name, x in rk.items():
        for k in (1, 3, 5): r[f"{name}@{k}"] = (x <= k).mean()
        r[f"{name}_avg5"] = avg5(x)
        for s in SYS:
            r[f"{name}@5_{s}"] = (x[st == s] <= 5).mean(); r[f"{name}_avg5_{s}"] = avg5(x[st == s])
    r["random@5"] = (np.minimum(5, D["NSVC"][te]) / D["NSVC"][te]).mean()
    rows.append(r)
    if seed % 20 == 19: print(seed + 1, "splits", round(time.time() - t0), "s", flush=True)
df = pd.DataFrame(rows); df.to_csv("system_conditional_results.csv", index=False)
def nb(d): J=len(d); m=d.mean(); v=d.var(ddof=1); ts=m/np.sqrt((1/J+0.3/0.7)*v); return m, 2*tdist.sf(abs(ts), J-1)
print("\nOverall (all systems), mean ± SD over splits")
for name in ("global_best_single", "system_best_single", "system_conditional", "borda"):
    print(f"  {name:20s}", "  ".join(f"AC@{k} {df[f'{name}@{k}'].mean():.3f}±{df[f'{name}@{k}'].std(ddof=1):.3f}" for k in (1,3,5)), f"Avg@5 {df[name+'_avg5'].mean():.3f}")
print(f"  random AC@5 {df['random@5'].mean():.3f}")
for a, b in (("system_conditional","global_best_single"),("system_conditional","system_best_single"),("system_best_single","global_best_single"),("borda","global_best_single")):
    for met in ("@1","@5","_avg5"):
        d=(df[a+met]-df[b+met]).to_numpy(); m,p=nb(d)
        print(f"  {a} - {b} {met}: {m:+.3f}  wins {np.mean(d>0)*100:.0f}%  ties {np.mean(d==0)*100:.0f}%  p={p:.3f}")
print("\nAC@5 by system (mean over splits)")
for s in SYS: print(" ", s, {name: round(df[f'{name}@5_{s}'].mean(),3) for name in ("global_best_single","system_best_single","system_conditional","borda")})
print("\nMean system-conditional weights (pc, lingam, granger):")
for s in SYS: print(" ", s, [round(df[f'w_{s}_{a}'].mean(),2) for a in ALGOS], " best single chosen:", df[f'sysbest_{s}'].value_counts().to_dict())
