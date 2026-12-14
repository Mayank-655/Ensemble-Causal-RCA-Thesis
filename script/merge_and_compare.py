"""
Merge the shards of the graph re-run and compare ranking variants.

Usage (from the repository root):

  python scripts/merge_and_compare.py --inputs colab_out kaggle_out --out results/raw_v2
  python scripts/merge_and_compare.py --out results/raw_v2              # already merged

What it does:
  1. copies every finished job from the input folders into --out (no overwrites);
  2. checks that all 645 cases x 3 algorithms are present and lists failures;
  3. checks that the new FORWARD ranking reproduces the original thesis ranking
     (results/raw/) - this confirms the environment matches the original run;
  4. reports AC@1/3/5 for each ranking variant against random guessing,
     on VALIDATION cases only unless --include-test is given.

Variants, all computed from the saved graphs:
  forward        original thesis method (PageRank on the graph as built)
  reversed       graph reversed before PageRank, as in RCAEval's reference code
  pc_directed_*  PC with its estimated edge directions kept (forward / reversed)
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.algorithms.base import pagerank_ranks  # noqa: E402
from src.preprocessing.service_level import collapse_ranks_to_services  # noqa: E402

ALGOS = ("pc", "lingam", "granger", "baro")


def merge(inputs, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for d in inputs:
        for j in glob.glob(str(Path(d) / "*.json")):
            npz = j[:-5] + ".npz"
            if not Path(npz).exists():
                continue  # unfinished job
            for src in (j, npz):
                dst = out / Path(src).name
                if not dst.exists():
                    shutil.copy2(src, dst); n += 1
    print(f"merged {n} new files into {out}")


def pc_directed_adj(raw: np.ndarray) -> np.ndarray:
    """causal-learn: raw[i,j] = -1 and raw[j,i] = 1 means i -> j. Return adj[effect, cause] = 1."""
    n = raw.shape[0]
    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = raw[i, j], raw[j, i]
            if a == 0 and b == 0:
                continue
            if a == -1 and b == 1:      # i -> j
                adj[j, i] = 1
            elif a == 1 and b == -1:    # j -> i
                adj[i, j] = 1
            else:                       # undirected or bidirected: both ways
                adj[i, j] = adj[j, i] = 1
    return adj


def ranks(adj, names):
    return collapse_ranks_to_services(pagerank_ranks(adj, names))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="*", default=[])
    ap.add_argument("--out", default="results/raw_v2")
    ap.add_argument("--include-test", action="store_true",
                    help="also report the test set; use ONCE, after choosing the variant on validation")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    class Tee:  # everything printed is also saved to comparison_summary.txt in --out
        def __init__(self, *streams): self.streams = streams
        def write(self, x):
            for st in self.streams: st.write(x)
        def flush(self):
            for st in self.streams: st.flush()
    sys.stdout = Tee(sys.__stdout__, open(out / "comparison_summary.txt", "w"))
    if a.inputs:
        merge(a.inputs, out)

    ids = []
    for f in ("data/splits/combined_validation_ids.txt", "data/splits/combined_test_ids.txt"):
        ids += [l.strip() for l in open(ROOT / f) if l.strip()]
    missing = [(c, al) for c in ids for al in ALGOS
               if not (out / f"{c.replace('/', '__')}__{al}.json").exists()]
    print(f"complete jobs: {len(ids) * 3 - len(missing)} / {len(ids) * 3}")
    if missing:
        print("  first missing:", missing[:5])

    rows, same, compared = [], {al: 0 for al in ALGOS}, {al: 0 for al in ALGOS}
    for j in sorted(glob.glob(str(out / "*.json"))):
        d = json.load(open(j))
        if "ranked_services_forward" not in d:
            continue
        z = np.load(j[:-5] + ".npz", allow_pickle=False)
        names = [str(x) for x in z["names"]]
        al, root = d["algorithm"], d["root_service"]
        if d.get("notes"):
            print("  fallback:", d["case_id"], al, d["notes"][:80])
        old = ROOT / "results" / "raw" / Path(j).name
        if old.exists():
            compared[al] += 1
            same[al] += json.load(open(old))["ranked_services"] == d["ranked_services_forward"]
        variants = {"forward": d["ranked_services_forward"], "reversed": d["ranked_services_reversed"]}
        if al == "pc":
            adj_d = pc_directed_adj(z["raw"])
            variants["pc_directed_forward"] = ranks(adj_d, names)
            variants["pc_directed_reversed"] = ranks(adj_d.T, names)
        n_svc = len(d["ranked_services_forward"])
        for v, rk in variants.items():
            rows.append({"case": d["case_id"], "split": d["split"], "system": d["system"][4:], "algo": al,
                         "variant": v, **{f"AC@{k}": int(root in rk[:k]) for k in (1, 3, 5)},
                         **{f"rand@{k}": min(k, n_svc) / n_svc for k in (1, 3, 5)}})

    print("\nReproduction check (new forward ranking identical to the thesis ranking):")
    for al in ALGOS:
        if compared[al]:
            print(f"  {al:8s} {same[al]}/{compared[al]} cases identical ({100*same[al]/compared[al]:.1f}%)")
    print("  Below ~95% for PC or LiNGAM usually means a different library version.")

    df = pd.DataFrame(rows)
    if df.empty:
        print("no results yet"); return
    splits = ["validation", "test"] if a.include_test else ["validation"]
    for sp in splits:
        sub = df[df.split == sp]
        print(f"\n=== {sp.upper()} (n = {sub.case.nunique()} cases) ===")
        cols = ["AC@1", "AC@3", "AC@5", "rand@1", "rand@3", "rand@5"]
        print(sub.groupby(["algo", "variant"])[cols].mean().round(3).to_string())
        print("\nAC@5 by system:")
        t = sub.pivot_table(index=["algo", "variant"], columns="system", values="AC@5", aggfunc="mean").round(3)
        t["random (all)"] = sub.groupby(["algo", "variant"])["rand@5"].mean().round(3)
        print(t.to_string())
    df.to_csv(out / "variant_hits_per_case.csv", index=False)
    print(f"\nper-case hits saved to {out / 'variant_hits_per_case.csv'}; this summary saved to {out / 'comparison_summary.txt'}")
    if not a.include_test:
        print("Test set not reported. Choose the variant on validation first, then run once with --include-test.")


if __name__ == "__main__":
    main()
