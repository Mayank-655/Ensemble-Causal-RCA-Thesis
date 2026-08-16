"""
Smoke test: run PC / LiNGAM / Granger on a few RE1 cases per system.

This is not neural-network training. Each case is preprocessed to service-level
metrics, each baseline produces a ranked service list, and we print top-k hits.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

# Allow running as ``python scripts/smoke_test.py`` from the repo root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.algorithms import ALGORITHMS
from src.evaluation.topk import ScoreBoard, hit_at_k
from src.preprocessing.config import PreprocessConfig
from src.preprocessing.load_re1 import discover_cases
from src.preprocessing.pipeline import prepare_case


def select_smoke_cases(data_root: Path, per_system: int) -> list:
    """Take the first ``per_system`` cases from each RE1 system (stable order)."""
    all_cases = discover_cases(data_root)
    by_system: Dict[str, list] = defaultdict(list)
    for case in all_cases:
        by_system[case.system].append(case)

    selected = []
    for system in ("RE1-OB", "RE1-SS", "RE1-TT"):
        chunk = by_system.get(system, [])[:per_system]
        print(f"[smoke] selected {len(chunk)} cases from {system}")
        selected.extend(chunk)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="RE1 service-level smoke test")
    parser.add_argument("--per-system", type=int, default=3, help="Cases per system")
    parser.add_argument(
        "--algorithms",
        type=str,
        default="pc,lingam,granger",
        help="Comma-separated algorithm names",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results/smoke_test_results.csv",
        help="CSV path for per-case results",
    )
    args = parser.parse_args()

    config = PreprocessConfig(metric_level="service")
    algo_names = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    for name in algo_names:
        if name not in ALGORITHMS:
            raise SystemExit(f"Unknown algorithm: {name}. Choose from {list(ALGORITHMS)}")

    cases = select_smoke_cases(config.data_root, args.per_system)
    boards = {name: ScoreBoard(name=name) for name in algo_names}
    rows: List[dict] = []

    print(
        f"[smoke] window_minutes={config.window_minutes} "
        f"points/side={config.expected_points_per_side()} "
        f"metric_level={config.metric_level}"
    )

    for case in cases:
        prepared = prepare_case(case, config=config, verbose=True)
        # Ensure the labeled root service exists among columns' services.
        metric_services = {
            c.rsplit("_", 1)[0] for c in prepared.data.columns if c != "time"
        }
        if prepared.root_service not in metric_services:
            print(
                f"  WARNING: root service {prepared.root_service} "
                f"not in metric services {sorted(metric_services)[:10]}..."
            )

        for name in algo_names:
            result = ALGORITHMS[name](prepared.data)
            boards[name].add(
                result.ranked_services,
                prepared.root_service,
                result.runtime_seconds,
            )
            row = {
                "system": prepared.system,
                "case": str(prepared.case_dir),
                "root_service": prepared.root_service,
                "root_fault": prepared.root_fault,
                "algorithm": name,
                "n_nodes": result.n_nodes,
                "runtime_s": round(result.runtime_seconds, 3),
                "hit@1": hit_at_k(result.ranked_services, prepared.root_service, 1),
                "hit@3": hit_at_k(result.ranked_services, prepared.root_service, 3),
                "hit@5": hit_at_k(result.ranked_services, prepared.root_service, 5),
                "top5_services": " | ".join(result.ranked_services[:5]),
                "notes": result.notes,
            }
            rows.append(row)
            print(
                f"  [{name}] nodes={result.n_nodes} "
                f"runtime={result.runtime_seconds:.1f}s "
                f"hits={row['hit@1']}/{row['hit@3']}/{row['hit@5']} "
                f"top5={result.ranked_services[:5]} "
                f"{('NOTES: ' + result.notes) if result.notes else ''}"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    print(f"\n[smoke] wrote {out_path}")

    print("\n=== Smoke summary (service-level AC@k) ===")
    for name, board in boards.items():
        s = board.summary()
        print(
            f"{name:8s} n={int(s.get('n', 0))} "
            f"AC@1={s.get('ac@1', 0):.2f} AC@3={s.get('ac@3', 0):.2f} "
            f"AC@5={s.get('ac@5', 0):.2f} Avg@5={s.get('avg@5', 0):.2f} "
            f"mean_runtime={s.get('mean_runtime_s', 0):.1f}s"
        )


if __name__ == "__main__":
    main()
