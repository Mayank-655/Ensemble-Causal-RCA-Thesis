"""
Ablation: combined ensemble CV with vs without socket fault cases.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_ensemble_cv import eval_borda, np_std
from src.ensemble.load_cases import load_validation_bundles, subset_bundles
from src.ensemble.weights import ConditionalWeightModel, FixedWeightModel, evaluate_weights_on_cases


def make_folds(bundles: Dict, seed: int = 42, n_folds: int = 5) -> List[dict]:
  cases = sorted(bundles.values(), key=lambda c: c.case_id)
  y = [f"{c.system}|{c.root_fault}" for c in cases]
  skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
  folds = []
  for fold_id, (tr, te) in enumerate(skf.split(list(range(len(cases))), y)):
    folds.append(
      {
        "fold": fold_id,
        "train_ids": [cases[i].case_id for i in sorted(tr)],
        "holdout_ids": [cases[i].case_id for i in sorted(te)],
      }
    )
  return folds


def run_cv(bundles: Dict, folds: List[dict], seed: int = 42) -> Dict[str, dict]:
  method_fold_metrics: Dict[str, List[dict]] = {
    "conditional": [],
    "fixed": [],
    "borda": [],
  }
  for fold in folds:
    fold_id = fold["fold"]
    train = subset_bundles(bundles, fold["train_ids"])
    hold = subset_bundles(bundles, fold["holdout_ids"])
    if not hold:
      continue

    method_fold_metrics["borda"].append(eval_borda(hold))
    fixed = FixedWeightModel.fit(train, seed=seed + fold_id)
    method_fold_metrics["fixed"].append(
      evaluate_weights_on_cases(hold, fixed.weight_fn)
    )
    cond = ConditionalWeightModel.fit(train, seed=seed + fold_id)
    method_fold_metrics["conditional"].append(
      evaluate_weights_on_cases(hold, cond.weight_fn)
    )

  summary = {}
  for method, metrics_list in method_fold_metrics.items():
    ac1 = [m["ac@1"] for m in metrics_list]
    ac3 = [m["ac@3"] for m in metrics_list]
    ac5 = [m["ac@5"] for m in metrics_list]
    summary[method] = {
      "ac@1_mean": sum(ac1) / len(ac1),
      "ac@1_std": float(np_std(ac1)),
      "ac@3_mean": sum(ac3) / len(ac3),
      "ac@3_std": float(np_std(ac3)),
      "ac@5_mean": sum(ac5) / len(ac5),
      "ac@5_std": float(np_std(ac5)),
    }
  return summary


def main() -> None:
  bundles = load_validation_bundles()
  n_all = len(bundles)
  n_socket = sum(1 for b in bundles.values() if b.root_fault == "socket")
  no_socket = {k: v for k, v in bundles.items() if v.root_fault != "socket"}
  socket_only = {k: v for k, v in bundles.items() if v.root_fault == "socket"}

  folds_all = json.loads(
    Path("data/splits/combined_validation_folds.json").read_text(encoding="utf-8")
  )["folds"]
  folds_no_socket = make_folds(no_socket, seed=42)
  folds_socket = make_folds(socket_only, seed=42, n_folds=5)

  print(f"Cases: all={n_all} no_socket={len(no_socket)} socket_only={len(socket_only)}")
  print()

  results = {
    "all_451": run_cv(bundles, folds_all),
    "no_socket_419": run_cv(no_socket, folds_no_socket),
    "socket_only_32": run_cv(socket_only, folds_socket),
  }

  for label, summary in results.items():
    print(f"=== {label} ===")
    for method in ("conditional", "fixed", "borda"):
      s = summary[method]
      print(
        f"  {method:12s} AC@1={s['ac@1_mean']:.3f}±{s['ac@1_std']:.3f}  "
        f"AC@3={s['ac@3_mean']:.3f}±{s['ac@3_std']:.3f}  "
        f"AC@5={s['ac@5_mean']:.3f}±{s['ac@5_std']:.3f}"
      )
    print()

  # Rank at AC@5 for each pool
  print("=== AC@5 ranking ===")
  for label, summary in results.items():
    ranked = sorted(summary.items(), key=lambda x: x[1]["ac@5_mean"], reverse=True)
    order = " > ".join(f"{m} ({s['ac@5_mean']:.3f})" for m, s in ranked)
    print(f"  {label}: {order}")

  out = Path("results/ensemble_cv_socket_ablation.json")
  out.write_text(json.dumps(results, indent=2), encoding="utf-8")
  print(f"\nWrote {out}")


if __name__ == "__main__":
  main()
