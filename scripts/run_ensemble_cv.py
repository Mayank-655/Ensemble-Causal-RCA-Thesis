"""
5-fold CV for ensemble weighting (validation only — never touches test).

Compares:
  (a) fault-type-conditional softmax model (Approach B, joint fit)
  (b) single fixed-weight softmax
  (c) Borda rank averaging (no learned weights)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ensemble.combine import ALGORITHMS, borda_combine
from src.ensemble.load_cases import load_validation_bundles, subset_bundles
from src.ensemble.weights import (
    ConditionalWeightModel,
    FixedWeightModel,
    evaluate_weights_on_cases,
)
from src.evaluation.topk import average_at_k, hit_at_k


def eval_borda(cases) -> Dict[str, float]:
    n = len(cases)
    if n == 0:
        return {"n": 0, "ac@1": 0.0, "ac@3": 0.0, "ac@5": 0.0, "avg@5": 0.0}
    hits = {1: 0, 3: 0, 5: 0}
    avg5 = 0.0
    for case in cases:
        ranking = borda_combine(case.ranked_by_algo)
        for k in (1, 3, 5):
            hits[k] += hit_at_k(ranking, case.root_service, k)
        avg5 += average_at_k(ranking, case.root_service, 5)
    return {
        "n": float(n),
        "ac@1": hits[1] / n,
        "ac@3": hits[3] / n,
        "ac@5": hits[5] / n,
        "avg@5": avg5 / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ensemble CV search (validation only)")
    parser.add_argument("--raw-dir", default="results/raw")
    parser.add_argument("--folds", default="data/splits/combined_validation_folds.json")
    parser.add_argument("--log-csv", default="results/ensemble_search_log.csv")
    parser.add_argument("--summary-csv", default="results/ensemble_cv_summary.csv")
    parser.add_argument("--weights-json", default="results/ensemble_conditional_weights_allval.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("[ensemble] loading validation bundles (test excluded)...")
    bundles = load_validation_bundles(Path(args.raw_dir))
    print(f"[ensemble] loaded {len(bundles)} validation cases")

    folds_doc = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    folds = folds_doc["folds"]

    log_rows: List[dict] = []
    method_fold_metrics: Dict[str, List[dict]] = {
        "conditional": [],
        "fixed": [],
        "borda": [],
    }

    for fold in folds:
        fold_id = fold["fold"]
        train = subset_bundles(bundles, fold["train_ids"])
        hold = subset_bundles(bundles, fold["holdout_ids"])
        print(
            f"\n[ensemble] fold={fold_id} train={len(train)} holdout={len(hold)}"
        )

        # (c) Borda — no fitting
        borda_metrics = eval_borda(hold)
        method_fold_metrics["borda"].append(borda_metrics)
        log_rows.append(
            {
                "fold": fold_id,
                "method": "borda",
                "phase": "holdout",
                "n": int(borda_metrics["n"]),
                "ac@1": round(borda_metrics["ac@1"], 6),
                "ac@3": round(borda_metrics["ac@3"], 6),
                "ac@5": round(borda_metrics["ac@5"], 6),
                "avg@5": round(borda_metrics["avg@5"], 6),
                "weights": "equal_borda",
            }
        )
        print(
            f"  borda     hold AC@1={borda_metrics['ac@1']:.3f} "
            f"AC@3={borda_metrics['ac@3']:.3f} AC@5={borda_metrics['ac@5']:.3f}"
        )

        # (b) fixed weights
        print("  fitting fixed-weight model...")
        fixed = FixedWeightModel.fit(train, seed=args.seed + fold_id)
        fixed_hold = evaluate_weights_on_cases(hold, fixed.weight_fn)
        fixed_train = evaluate_weights_on_cases(train, fixed.weight_fn)
        method_fold_metrics["fixed"].append(fixed_hold)
        wstr = ",".join(f"{a}={fixed.weights[a]:.4f}" for a in ALGORITHMS)
        for phase, metrics in (("train", fixed_train), ("holdout", fixed_hold)):
            log_rows.append(
                {
                    "fold": fold_id,
                    "method": "fixed",
                    "phase": phase,
                    "n": int(metrics["n"]),
                    "ac@1": round(metrics["ac@1"], 6),
                    "ac@3": round(metrics["ac@3"], 6),
                    "ac@5": round(metrics["ac@5"], 6),
                    "avg@5": round(metrics["avg@5"], 6),
                    "weights": wstr,
                }
            )
        print(
            f"  fixed     hold AC@1={fixed_hold['ac@1']:.3f} "
            f"AC@3={fixed_hold['ac@3']:.3f} AC@5={fixed_hold['ac@5']:.3f} "
            f"w=[{wstr}]"
        )

        # (a) conditional Approach B
        print("  fitting conditional (Approach B) model jointly...")
        cond = ConditionalWeightModel.fit(train, seed=args.seed + fold_id)
        cond_hold = evaluate_weights_on_cases(hold, cond.weight_fn)
        cond_train = evaluate_weights_on_cases(train, cond.weight_fn)
        method_fold_metrics["conditional"].append(cond_hold)
        # serialize per-fault weights for the log
        parts = []
        for f, w in sorted(cond.weights_by_fault.items()):
            parts.append(
                f + ":" + "/".join(f"{w[a]:.3f}" for a in ALGORITHMS)
            )
        wstr_c = ";".join(parts)
        for phase, metrics in (("train", cond_train), ("holdout", cond_hold)):
            log_rows.append(
                {
                    "fold": fold_id,
                    "method": "conditional",
                    "phase": phase,
                    "n": int(metrics["n"]),
                    "ac@1": round(metrics["ac@1"], 6),
                    "ac@3": round(metrics["ac@3"], 6),
                    "ac@5": round(metrics["ac@5"], 6),
                    "avg@5": round(metrics["avg@5"], 6),
                    "weights": wstr_c,
                }
            )
        print(
            f"  cond      hold AC@1={cond_hold['ac@1']:.3f} "
            f"AC@3={cond_hold['ac@3']:.3f} AC@5={cond_hold['ac@5']:.3f}"
        )
        for f, w in sorted(cond.weights_by_fault.items()):
            print(
                f"    fault={f:5s} pc={w['pc']:.3f} "
                f"lingam={w['lingam']:.3f} granger={w['granger']:.3f}"
            )

    # Write search log
    log_path = Path(args.log_csv)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "fold",
                "method",
                "phase",
                "n",
                "ac@1",
                "ac@3",
                "ac@5",
                "avg@5",
                "weights",
            ],
        )
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"\n[ensemble] wrote {log_path}")

    # CV summary (mean ± std over folds, holdout only)
    summary_rows = []
    print("\n=== CV holdout summary (validation only) ===")
    for method, metrics_list in method_fold_metrics.items():
        ac1 = [m["ac@1"] for m in metrics_list]
        ac3 = [m["ac@3"] for m in metrics_list]
        ac5 = [m["ac@5"] for m in metrics_list]
        avg = [m["avg@5"] for m in metrics_list]
        row = {
            "method": method,
            "ac@1_mean": sum(ac1) / len(ac1),
            "ac@1_std": float(np_std(ac1)),
            "ac@3_mean": sum(ac3) / len(ac3),
            "ac@3_std": float(np_std(ac3)),
            "ac@5_mean": sum(ac5) / len(ac5),
            "ac@5_std": float(np_std(ac5)),
            "avg@5_mean": sum(avg) / len(avg),
            "avg@5_std": float(np_std(avg)),
        }
        summary_rows.append(row)
        print(
            f"{method:12s} AC@1={row['ac@1_mean']:.3f}±{row['ac@1_std']:.3f}  "
            f"AC@3={row['ac@3_mean']:.3f}±{row['ac@3_std']:.3f}  "
            f"AC@5={row['ac@5_mean']:.3f}±{row['ac@5_std']:.3f}"
        )

    summary_path = Path(args.summary_csv)
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        for row in summary_rows:
            out = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}
            writer.writerow(out)
    print(f"[ensemble] wrote {summary_path}")

    # Fit conditional on ALL validation (inspection only — not a test claim)
    print("\n[ensemble] fitting conditional model on ALL combined validation cases (inspection)...")
    all_cases = list(bundles.values())
    final_cond = ConditionalWeightModel.fit(all_cases, seed=args.seed)
    final_fixed = FixedWeightModel.fit(all_cases, seed=args.seed)
    weights_payload = {
        "note": (
            "Fitted on all validation cases for sanity-check against Table 6.2. "
            "Not a test-set result. Await confirmation before finalizing."
        ),
        "conditional_weights_by_fault": final_cond.weights_by_fault,
        "fixed_weights": final_fixed.weights,
        "all_val_metrics": {
            "conditional": evaluate_weights_on_cases(all_cases, final_cond.weight_fn),
            "fixed": evaluate_weights_on_cases(all_cases, final_fixed.weight_fn),
            "borda": eval_borda(all_cases),
        },
    }
    weights_path = Path(args.weights_json)
    weights_path.write_text(json.dumps(weights_payload, indent=2), encoding="utf-8")
    print(f"[ensemble] wrote {weights_path}")
    print("\nPer-fault weights (all-validation fit, for sanity check):")
    for f, w in sorted(final_cond.weights_by_fault.items()):
        print(
            f"  {f:5s}: PC={w['pc']:.3f}  LiNGAM={w['lingam']:.3f}  "
            f"Granger={w['granger']:.3f}"
        )
    print(
        "  fixed: "
        + ", ".join(f"{a}={final_fixed.weights[a]:.3f}" for a in ALGORITHMS)
    )
    print("\n[ensemble] DONE — test set was not touched. Awaiting confirmation.")


def np_std(vals: List[float]) -> float:
    if len(vals) <= 1:
        return 0.0
    m = sum(vals) / len(vals)
    return (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5


if __name__ == "__main__":
    main()
