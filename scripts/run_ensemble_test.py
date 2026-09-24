"""
Final locked ensemble evaluation on the combined test set (n=194).

Fits fixed and conditional weight models on ALL combined validation cases,
then scores every test case with fixed, conditional, and Borda. Reports
aggregate accuracy and paired significance tests.

This is the single pre-registered test evaluation — run once only.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_ensemble_cv import eval_borda
from src.ensemble.combine import ALGORITHMS, borda_combine, weighted_reciprocal_rank_combine
from src.ensemble.load_cases import load_test_bundles, load_validation_bundles
from src.ensemble.weights import (
    ConditionalWeightModel,
    FixedWeightModel,
    evaluate_weights_on_cases,
)
from src.evaluation.topk import hit_at_k


def paired_tests(a: np.ndarray, b: np.ndarray, label: str) -> dict:
    diff = a - b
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

    a_bin = (a > 0).astype(int)
    b_bin = (b > 0).astype(int)
    n01 = int(np.sum((a_bin == 0) & (b_bin == 1)))
    n10 = int(np.sum((a_bin == 1) & (b_bin == 0)))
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
    parser = argparse.ArgumentParser(description="Final locked ensemble test evaluation")
    parser.add_argument("--raw-dir", default="results/raw")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--summary-csv", default="results/ensemble_test_summary.csv")
    parser.add_argument("--significance-csv", default="results/ensemble_test_significance.csv")
    parser.add_argument("--weights-json", default="results/ensemble_test_weights.json")
    parser.add_argument("--per-case-json", default="results/ensemble_test_per_case.json")
    args = parser.parse_args()

    print("[test] loading combined validation bundles (for weight fitting)...")
    val_bundles = load_validation_bundles(Path(args.raw_dir))
    val_cases = list(val_bundles.values())
    print(f"[test] validation n={len(val_cases)}")

    print("[test] loading combined test bundles...")
    test_bundles = load_test_bundles(Path(args.raw_dir))
    test_cases = list(test_bundles.values())
    print(f"[test] test n={len(test_cases)}")
    if len(test_cases) != 194:
        raise SystemExit(f"Expected 194 test cases with all 3 algos, got {len(test_cases)}")

    print("[test] fitting fixed-weight model on all validation...")
    fixed = FixedWeightModel.fit(val_cases, seed=args.seed)
    print("[test] fitting conditional model on all validation...")
    cond = ConditionalWeightModel.fit(val_cases, seed=args.seed)

    summary = {
        "fixed": evaluate_weights_on_cases(test_cases, fixed.weight_fn),
        "conditional": evaluate_weights_on_cases(test_cases, cond.weight_fn),
        "borda": eval_borda(test_cases),
    }

    print("\n=== Combined test results (n=194) ===")
    summary_rows = []
    for method in ("fixed", "conditional", "borda"):
        m = summary[method]
        row = {
            "method": method,
            "n": int(m["n"]),
            "ac@1": m["ac@1"],
            "ac@3": m["ac@3"],
            "ac@5": m["ac@5"],
            "avg@5": m["avg@5"],
        }
        summary_rows.append(row)
        print(
            f"{method:12s} AC@1={m['ac@1']:.3f}  "
            f"AC@3={m['ac@3']:.3f}  AC@5={m['ac@5']:.3f}  Avg@5={m['avg@5']:.3f}"
        )

    summary_path = Path(args.summary_csv)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        for row in summary_rows:
            out = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}
            writer.writerow(out)
    print(f"\n[test] wrote {summary_path}")

    per_case: Dict[str, dict] = {}
    for case in test_cases:
        ranks_f = weighted_reciprocal_rank_combine(
            case.ranked_by_algo, fixed.weight_fn(case)
        )
        ranks_c = weighted_reciprocal_rank_combine(
            case.ranked_by_algo, cond.weight_fn(case)
        )
        ranks_b = borda_combine(case.ranked_by_algo)
        per_case[case.case_id] = {
            "system": case.system,
            "root_fault": case.root_fault,
            "fixed": {k: hit_at_k(ranks_f, case.root_service, k) for k in (1, 3, 5)},
            "conditional": {k: hit_at_k(ranks_c, case.root_service, k) for k in (1, 3, 5)},
            "borda": {k: hit_at_k(ranks_b, case.root_service, k) for k in (1, 3, 5)},
        }

    per_case_path = Path(args.per_case_json)
    per_case_path.write_text(json.dumps(per_case, indent=2), encoding="utf-8")
    print(f"[test] wrote {per_case_path}")

    sig_rows = []
    comparisons = [
        ("conditional", "fixed", "conditional_vs_fixed"),
        ("conditional", "borda", "conditional_vs_borda"),
        ("fixed", "borda", "fixed_vs_borda"),
    ]
    print("\n=== Paired significance (test set) ===")
    for k in (1, 3, 5):
        for method_a, method_b, label in comparisons:
            a = np.array([per_case[cid][method_a][k] for cid in sorted(per_case)])
            b = np.array([per_case[cid][method_b][k] for cid in sorted(per_case)])
            r = paired_tests(a, b, f"{label}@AC{k}")
            r["metric"] = f"AC@{k}"
            sig_rows.append(r)
            sig = "YES" if isinstance(r["wilcoxon_p"], float) and r["wilcoxon_p"] < 0.05 else "no"
            print(
                f"AC@{k} {label}: diff={r['mean_diff_a_minus_b']:+.4f}  "
                f"Wilcoxon p={r['wilcoxon_p']}  ({sig})"
            )

    sig_path = Path(args.significance_csv)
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
    with sig_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in sig_rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})
    print(f"\n[test] wrote {sig_path}")

    weights_payload = {
        "note": "Final locked test evaluation. Weights fitted on all 451 combined validation cases.",
        "validation_n": len(val_cases),
        "test_n": len(test_cases),
        "seed": args.seed,
        "primary_method": "fixed",
        "fixed_weights": fixed.weights,
        "conditional_weights_by_fault": cond.weights_by_fault,
        "test_metrics": summary,
    }
    weights_path = Path(args.weights_json)
    weights_path.write_text(json.dumps(weights_payload, indent=2), encoding="utf-8")
    print(f"[test] wrote {weights_path}")
    print(
        "  fixed: "
        + ", ".join(f"{a}={fixed.weights[a]:.3f}" for a in ALGORITHMS)
    )
    print("\n[test] FINAL LOCKED EVALUATION COMPLETE.")


if __name__ == "__main__":
    main()
