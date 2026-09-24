"""
Summarize baseline results for the VALIDATION split only.

Deliberately ignores test-set JSONs for any accuracy aggregation so the held-out
test set stays untouched until the final ensemble evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.topk import ScoreBoard
from src.preprocessing.splits import (
    load_combined_split_ids,
    load_re2_split_ids,
    load_split_ids,
)


def load_validation_results(raw_dir: Path, val_ids: set) -> List[dict]:
    """Load per-case JSON results whose split/case_id is in the validation set."""
    rows: List[dict] = []
    for path in sorted(raw_dir.glob("*.json")):
        if path.name.endswith("__FAILED.json") or path.name.endswith(".tmp"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("error"):
            continue
        # Prefer explicit split tag; also require case_id in validation list.
        if data.get("case_id") not in val_ids:
            continue
        if data.get("split") == "test":
            # Hard guard: never include test rows even if mis-listed.
            continue
        if data.get("split") not in {None, "validation"}:
            continue
        rows.append(data)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Validation-only baseline summary")
    parser.add_argument("--raw-dir", type=str, default="results/raw")
    parser.add_argument("--splits-dir", type=str, default="data/splits")
    parser.add_argument("--out-dir", type=str, default="results/validation_summary")
    parser.add_argument(
        "--pool",
        choices=("re1", "re2", "combined"),
        default="re1",
        help="Which validation ID list to summarize (default: re1)",
    )
    args = parser.parse_args()

    splits_dir = Path(args.splits_dir)
    if args.pool == "re2":
        val_ids, test_ids = load_re2_split_ids(splits_dir)
    elif args.pool == "combined":
        val_ids, test_ids = load_combined_split_ids(splits_dir)
    else:
        val_ids, test_ids = load_split_ids(splits_dir)
    val_set = set(val_ids)
    rows = load_validation_results(Path(args.raw_dir), val_set)

    print(
        f"[summary] validation cases in split={len(val_ids)}; "
        f"loaded validation result rows={len(rows)}; "
        f"test IDs held out (not summarized)={len(test_ids)}"
    )
    print(
        "[summary] CONFIRMATION: no test-set accuracy numbers are computed or printed."
    )

    boards: Dict[str, ScoreBoard] = {}
    by_system = defaultdict(lambda: defaultdict(list))
    by_fault = defaultdict(lambda: defaultdict(list))

    for row in rows:
        algo = row["algorithm"]
        boards.setdefault(algo, ScoreBoard(name=algo))
        boards[algo].add(row["ranked_services"], row["root_service"], row["runtime_seconds"])
        by_system[row["system"]][algo].append(row)
        by_fault[row["root_fault"]][algo].append(row)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    overall_path = out_dir / "overall_by_algorithm.csv"
    with overall_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["algorithm", "n", "ac@1", "ac@3", "ac@5", "avg@5", "mean_runtime_s"],
        )
        writer.writeheader()
        print("\n=== VALIDATION overall ===")
        for algo, board in sorted(boards.items()):
            s = board.summary()
            writer.writerow(
                {
                    "algorithm": algo,
                    "n": int(s.get("n", 0)),
                    "ac@1": round(s.get("ac@1", 0.0), 4),
                    "ac@3": round(s.get("ac@3", 0.0), 4),
                    "ac@5": round(s.get("ac@5", 0.0), 4),
                    "avg@5": round(s.get("avg@5", 0.0), 4),
                    "mean_runtime_s": round(s.get("mean_runtime_s", 0.0), 3),
                }
            )
            print(
                f"{algo:8s} n={int(s.get('n', 0))} "
                f"AC@1={s.get('ac@1', 0):.3f} AC@3={s.get('ac@3', 0):.3f} "
                f"AC@5={s.get('ac@5', 0):.3f} Avg@5={s.get('avg@5', 0):.3f} "
                f"runtime={s.get('mean_runtime_s', 0):.1f}s"
            )

    def _agg_table(grouping: dict, out_name: str, key_name: str) -> None:
        path = out_dir / out_name
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[key_name, "algorithm", "n", "ac@1", "ac@3", "ac@5", "avg@5"],
            )
            writer.writeheader()
            print(f"\n=== VALIDATION by {key_name} ===")
            for key in sorted(grouping.keys()):
                for algo in sorted(grouping[key].keys()):
                    board = ScoreBoard(name=algo)
                    for row in grouping[key][algo]:
                        board.add(
                            row["ranked_services"],
                            row["root_service"],
                            row["runtime_seconds"],
                        )
                    s = board.summary()
                    writer.writerow(
                        {
                            key_name: key,
                            "algorithm": algo,
                            "n": int(s.get("n", 0)),
                            "ac@1": round(s.get("ac@1", 0.0), 4),
                            "ac@3": round(s.get("ac@3", 0.0), 4),
                            "ac@5": round(s.get("ac@5", 0.0), 4),
                            "avg@5": round(s.get("avg@5", 0.0), 4),
                        }
                    )
                    print(
                        f"{key:18s} {algo:8s} n={int(s.get('n', 0))} "
                        f"AC@1={s.get('ac@1', 0):.3f} AC@3={s.get('ac@3', 0):.3f} "
                        f"AC@5={s.get('ac@5', 0):.3f}"
                    )

    _agg_table(by_system, "by_system.csv", "system")
    _agg_table(by_fault, "by_fault.csv", "fault")
    print(f"\n[summary] wrote tables under {out_dir}")


if __name__ == "__main__":
    main()
