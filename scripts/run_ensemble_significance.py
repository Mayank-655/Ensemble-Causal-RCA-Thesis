"""
Paired significance tests for ensemble methods (validation, out-of-fold).

For each of the 5 CV folds, fit Conditional and Fixed on the train fold, then
score every holdout case with Conditional, Fixed, and Borda. Concatenate all
holdout cases (≈262 paired observations) and run Wilcoxon / paired t-tests on
per-case hit@k differences. McNemar is also reported for binary hits.

Does not touch the test set.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ensemble.combine import borda_combine, weighted_reciprocal_rank_combine
from src.ensemble.load_cases import load_validation_bundles, subset_bundles
from src.ensemble.weights import ConditionalWeightModel, FixedWeightModel
from src.evaluation.topk import hit_at_k


def paired_tests(a: np.ndarray, b: np.ndarray, label: str) -> dict:
    """Compare paired per-case scores a vs b (e.g. hit@k vectors)."""
    diff = a - b
    # Wilcoxon needs non-zero differences
    nonzero = diff[diff != 0]
    if len(nonzero) >= 1:
        try:
            w_stat, w_p = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        except ValueError:
            w_stat, w_p = np.nan, np.nan
    else:
        w_stat, w_p = np.nan, 1.0

    if len(a) >= 2 and np.std(diff) > 0:
        t_stat, t_p = stats.ttest_rel(a, b)
    else:
        t_stat, t_p = np.nan, np.nan

    # McNemar for binary: discordant pairs
    a_bin = (a > 0).astype(int)
    b_bin = (b > 0).astype(int)
    n01 = int(np.sum((a_bin == 0) & (b_bin == 1)))
    n10 = int(np.sum((a_bin == 1) & (b_bin == 0)))
    # exact binomial McNemar (two-sided)
    n_disc = n01 + n10
    if n_disc > 0:
        m_p = stats.binomtest(n10, n_disc, 0.5, alternative="two-sided").pvalue
    else:
        m_p = 1.0

    return {
        "comparison": label,
        "n": int(len(a)),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff_a_minus_b": float(np.mean(diff)),
        "n_nonzero_diff": int(np.sum(diff != 0)),
        "wilcoxon_stat": float(w_stat) if w_stat == w_stat else "",
        "wilcoxon_p": float(w_p) if w_p == w_p else "",
        "paired_t_stat": float(t_stat) if t_stat == t_stat else "",
        "paired_t_p": float(t_p) if t_p == t_p else "",
        "mcnemar_n10_a_win": n10,
        "mcnemar_n01_b_win": n01,
        "mcnemar_p": float(m_p),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="results/raw")
    parser.add_argument(
        "--folds",
        default="data/splits/combined_validation_folds.json",
    )
    parser.add_argument("--out-csv", default="results/ensemble_significance.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    bundles = load_validation_bundles(Path(args.raw_dir))
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))["folds"]

    # Per-case OOF hits: case_id -> method -> k -> 0/1
    oof: Dict[str, Dict[str, Dict[int, int]]] = {}

    for fold in folds:
        fold_id = fold["fold"]
        train = subset_bundles(bundles, fold["train_ids"])
        hold = subset_bundles(bundles, fold["holdout_ids"])
        print(f"[sig] fold={fold_id} fitting models on n_train={len(train)}...")
        fixed = FixedWeightModel.fit(train, seed=args.seed + fold_id)
        cond = ConditionalWeightModel.fit(train, seed=args.seed + fold_id)

        for case in hold:
            ranks_c = weighted_reciprocal_rank_combine(
                case.ranked_by_algo, cond.weight_fn(case)
            )
            ranks_f = weighted_reciprocal_rank_combine(
                case.ranked_by_algo, fixed.weight_fn(case)
            )
            ranks_b = borda_combine(case.ranked_by_algo)
            oof[case.case_id] = {
                "conditional": {k: hit_at_k(ranks_c, case.root_service, k) for k in (1, 3, 5)},
                "fixed": {k: hit_at_k(ranks_f, case.root_service, k) for k in (1, 3, 5)},
                "borda": {k: hit_at_k(ranks_b, case.root_service, k) for k in (1, 3, 5)},
            }

    print(f"[sig] collected OOF paired cases: {len(oof)}")
    rows = []
    for k in (1, 3, 5):
        cond_v = np.array([oof[cid]["conditional"][k] for cid in sorted(oof)])
        fixed_v = np.array([oof[cid]["fixed"][k] for cid in sorted(oof)])
        borda_v = np.array([oof[cid]["borda"][k] for cid in sorted(oof)])

        r1 = paired_tests(cond_v, fixed_v, f"conditional_vs_fixed@AC{k}")
        r1["metric"] = f"AC@{k}"
        rows.append(r1)
        r2 = paired_tests(cond_v, borda_v, f"conditional_vs_borda@AC{k}")
        r2["metric"] = f"AC@{k}"
        rows.append(r2)

        print(
            f"\nAC@{k}: cond={cond_v.mean():.3f} fixed={fixed_v.mean():.3f} "
            f"borda={borda_v.mean():.3f}"
        )
        print(
            f"  Cond vs Fixed: diff={r1['mean_diff_a_minus_b']:+.4f}  "
            f"Wilcoxon p={r1['wilcoxon_p']}  t p={r1['paired_t_p']}  "
            f"McNemar p={r1['mcnemar_p']:.4f} (cond_only={r1['mcnemar_n10_a_win']}, "
            f"fixed_only={r1['mcnemar_n01_b_win']})"
        )
        print(
            f"  Cond vs Borda: diff={r2['mean_diff_a_minus_b']:+.4f}  "
            f"Wilcoxon p={r2['wilcoxon_p']}  t p={r2['paired_t_p']}  "
            f"McNemar p={r2['mcnemar_p']:.4f} (cond_only={r2['mcnemar_n10_a_win']}, "
            f"borda_only={r2['mcnemar_n01_b_win']})"
        )

    out = Path(args.out_csv)
    fieldnames = [
        "metric",
        "comparison",
        "n",
        "mean_a",
        "mean_b",
        "mean_diff_a_minus_b",
        "n_nonzero_diff",
        "wilcoxon_stat",
        "wilcoxon_p",
        "paired_t_stat",
        "paired_t_p",
        "mcnemar_n10_a_win",
        "mcnemar_n01_b_win",
        "mcnemar_p",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})
    print(f"\n[sig] wrote {out}")
    print("[sig] test set not touched.")


if __name__ == "__main__":
    main()
