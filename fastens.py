"""Vectorised re-implementation of src/ensemble (same maths) for repeated-split analysis."""
import json, glob
import numpy as np

ALGOS = ("pc", "lingam", "granger")
FAULTS = ("cpu", "delay", "disk", "loss", "mem", "socket")

def load(R, prefix="results/raw", key="ranked_services", algos=ALGOS):
    cases = {}
    for f in glob.glob(__import__("os").path.join(R, prefix, "*.json")):
        d = json.load(open(f))
        if d["algorithm"] not in algos: continue
        c = cases.setdefault(d["case_id"], {"root": d["root_service"], "fault": d["root_fault"],
                                            "system": d["system"][4:], "re": d["case_id"][:3], "rank": {}})
        c["rank"][d["algorithm"]] = d[key]
    ids = sorted(cases)
    A = len(algos)
    smax = max(len(set().union(*[c["rank"][a] for a in algos])) for c in cases.values())
    n = len(ids)
    RR = np.zeros((n, A, smax)); BORDA = np.zeros((n, smax)); MASK = np.zeros((n, smax), bool)
    NAMEORD = np.zeros((n, smax)); ROOT = np.zeros(n, int); NSVC = np.zeros(n, int); SINGLE = np.zeros((n, A), int)
    for i, cid in enumerate(ids):
        c = cases[cid]
        svcs = sorted(set().union(*[c["rank"][a] for a in algos]))   # alphabetical = tie-break order
        idx = {s: j for j, s in enumerate(svcs)}
        MASK[i, :len(svcs)] = True; NAMEORD[i, :len(svcs)] = np.arange(len(svcs)); NSVC[i] = len(svcs)
        ROOT[i] = idx.get(c["root"], -1)
        for a_i, a in enumerate(algos):
            rk = c["rank"][a]; pos = {s: r for r, s in enumerate(rk)}; L = len(rk)
            for s, j in idx.items():
                r = pos.get(s, L)
                RR[i, a_i, j] = 1.0 / (r + 1.0)
                BORDA[i, j] += (L - r) if s in pos else 0.0
            SINGLE[i, a_i] = pos.get(c["root"], 10**6) + 1        # 1-based rank of the root in each algorithm
    meta = {k: np.array([cases[c][k] for c in ids]) for k in ("fault", "system", "re")}
    return dict(ids=np.array(ids), RR=RR, BORDA=BORDA, MASK=MASK, NAMEORD=NAMEORD, ROOT=ROOT,
                NSVC=NSVC, SINGLE=SINGLE, algos=algos, **meta)

def root_rank(scores, D, sel):
    """1-based position of the root after sorting by -score, ties by service name."""
    sc = scores; r = D["ROOT"][sel]
    rs = sc[np.arange(len(r)), r][:, None]
    nm = D["NAMEORD"][sel]; rn = nm[np.arange(len(r)), r][:, None]
    m = D["MASK"][sel]
    better = ((sc > rs) | ((sc == rs) & (nm < rn))) & m
    return better.sum(1) + 1

def softmax_logits(z):
    l = np.concatenate([z, [0.0]]); e = np.exp(l - l.max()); return e / e.sum()

def wrrf_rank(D, sel, W):          # W: (n_sel, A)
    sc = np.einsum("na,nas->ns", W, D["RR"][sel])
    return root_rank(sc, D, sel)

def borda_rank(D, sel):
    return root_rank(D["BORDA"][sel], D, sel)

def avg5(rank):
    return np.mean([(rank <= k).mean() for k in range(1, 6)])

def fit_fixed(D, sel, seed=42):
    from scipy.optimize import differential_evolution
    A = len(D["algos"]); nsel = sel.sum() if sel.dtype == bool else len(sel)
    obj = lambda x: -avg5(wrrf_rank(D, sel, np.tile(softmax_logits(x), (nsel, 1))))
    res = differential_evolution(obj, [(-4, 4)] * (A - 1), seed=seed, polish=True, workers=1, updating="immediate")
    return softmax_logits(res.x)

def fit_conditional(D, sel, seed=42):
    from scipy.optimize import differential_evolution
    A = len(D["algos"]); f = D["fault"][sel]; fi = np.array([FAULTS.index(x) for x in f])
    def W_from(x):
        tab = np.stack([softmax_logits(x[(A - 1) * i:(A - 1) * (i + 1)]) for i in range(len(FAULTS))])
        return tab, tab[fi]
    obj = lambda x: -avg5(wrrf_rank(D, sel, W_from(x)[1]))
    res = differential_evolution(obj, [(-4, 4)] * ((A - 1) * len(FAULTS)), seed=seed, polish=True, workers=1,
                                 updating="immediate", maxiter=50, popsize=12)
    return W_from(res.x)[0]

def apply_conditional(D, sel, tab):
    fi = np.array([FAULTS.index(x) for x in D["fault"][sel]]); return wrrf_rank(D, sel, tab[fi])

def fit_group_conditional(D, sel, groups, levels, seed=42, maxiter=50, popsize=12):
    """Same as Conditional, but the weights depend on an arbitrary observable group (e.g. system)."""
    from scipy.optimize import differential_evolution
    A = len(D["algos"]); gi = np.array([levels.index(x) for x in groups[sel]])
    def tab_from(x):
        return np.stack([softmax_logits(x[(A - 1) * i:(A - 1) * (i + 1)]) for i in range(len(levels))])
    obj = lambda x: -avg5(wrrf_rank(D, sel, tab_from(x)[gi]))
    res = differential_evolution(obj, [(-4, 4)] * ((A - 1) * len(levels)), seed=seed, polish=True, workers=1,
                                 updating="immediate", maxiter=maxiter, popsize=popsize)
    return tab_from(res.x)
