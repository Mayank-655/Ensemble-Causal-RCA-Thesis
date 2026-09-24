"""
Full RE1 baseline runner with per-case checkpointing.

Runs PC, LiNGAM, and Granger on every case once (validation + test tagged),
writes each algorithm result to disk immediately, and skips existing files so
the job is safely resumable after interruption.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.algorithms import ALGORITHMS
from src.evaluation.topk import hit_at_k
from src.preprocessing.config import PreprocessConfig
from src.preprocessing.load_cases import RE2_SYSTEMS, CasePaths, discover_cases as discover_dataset_cases
from src.preprocessing.load_re1 import discover_cases as discover_re1_cases
from src.preprocessing.pipeline import prepare_case
from src.preprocessing.splits import (
    case_id_from_paths,
    case_id_to_safe_stem,
    create_splits,
    load_re2_split_ids,
    load_split_ids,
    split_membership,
)


def result_path(raw_dir: Path, case_id: str, algorithm: str) -> Path:
    """Path for one case × algorithm JSON result."""
    return raw_dir / f"{case_id_to_safe_stem(case_id)}__{algorithm}.json"


def append_progress(progress_path: Path, message: str) -> None:
    """Append a timestamped line to the progress log."""
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with progress_path.open("a", encoding="utf-8") as f:
        f.write(f"[{ts}] {message}\n")


def count_completed(
    raw_dir: Path,
    case_ids: Sequence[str],
    algorithms: Sequence[str],
) -> int:
    """Count cases that already have results for every requested algorithm."""
    done = 0
    for case_id in case_ids:
        if all(result_path(raw_dir, case_id, a).exists() for a in algorithms):
            done += 1
    return done


def write_result(path: Path, payload: dict) -> None:
    """Atomically-ish write JSON (write temp then replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def index_cases(data_root: Path, dataset: str) -> Dict[str, CasePaths]:
    """Map case_id -> CasePaths."""
    out: Dict[str, CasePaths] = {}
    if dataset == "re2":
        cases = discover_dataset_cases(data_root, systems=RE2_SYSTEMS)
    else:
        cases = discover_re1_cases(data_root)
    for case in cases:
        cid = case_id_from_paths(case, data_root)
        out[cid] = case
    return out


def run_one_algorithm(
    prepared,
    case_id: str,
    split: str,
    algorithm: str,
    raw_dir: Path,
    force: bool,
) -> str:
    """
    Run one algorithm if needed; return status: written | skipped | failed.
    """
    out_path = result_path(raw_dir, case_id, algorithm)
    if out_path.exists() and not force:
        return "skipped"

    try:
        result = ALGORITHMS[algorithm](prepared.data)
        payload = {
            "case_id": case_id,
            "split": split,
            "system": prepared.system,
            "root_service": prepared.root_service,
            "root_fault": prepared.root_fault,
            "algorithm": algorithm,
            "n_nodes": result.n_nodes,
            "runtime_seconds": result.runtime_seconds,
            "ranked_metrics": result.ranked_metrics,
            "ranked_services": result.ranked_services,
            "top5_services": result.ranked_services[:5],
            # Per-case hits are stored for later analysis; summaries must
            # filter to validation only and must never report test aggregates
            # until the final locked evaluation.
            "hit_at_1": hit_at_k(result.ranked_services, prepared.root_service, 1),
            "hit_at_3": hit_at_k(result.ranked_services, prepared.root_service, 3),
            "hit_at_5": hit_at_k(result.ranked_services, prepared.root_service, 5),
            "notes": result.notes,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_result(out_path, payload)
        return "written"
    except Exception as exc:
        payload = {
            "case_id": case_id,
            "split": split,
            "system": prepared.system,
            "root_service": prepared.root_service,
            "root_fault": prepared.root_fault,
            "algorithm": algorithm,
            "error": str(exc),
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_result(out_path.with_name(out_path.stem + "__FAILED.json"), payload)
        return "failed"


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Baseline runner with checkpointing")
    parser.add_argument(
        "--dataset",
        type=str,
        choices=("re1", "re2"),
        default="re1",
        help="Benchmark suite (default: re1)",
    )
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--splits-dir", type=str, default="data/splits")
    parser.add_argument("--raw-dir", type=str, default="results/raw")
    parser.add_argument("--progress-log", type=str, default="results/progress.log")
    parser.add_argument(
        "--algorithms",
        type=str,
        default="pc,lingam,granger",
        help="Comma-separated algorithms",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of cases (for resume tests / smoke)",
    )
    parser.add_argument(
        "--case-ids",
        type=str,
        default=None,
        help="Optional comma-separated case IDs to run (overrides discovery order filter)",
    )
    parser.add_argument("--force", action="store_true", help="Recompute even if JSON exists")
    parser.add_argument(
        "--ensure-splits",
        action="store_true",
        default=True,
        help="Create RE1 splits if missing (RE2: no-op; use create_expansion_splits.py)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    dataset = args.dataset
    data_root = Path(args.data_root or ("data/RE2" if dataset == "re2" else "data/RE1"))
    splits_dir = Path(args.splits_dir)
    raw_dir = Path(args.raw_dir)
    progress_path = Path(args.progress_log)
    algorithms = [a.strip() for a in args.algorithms.split(",") if a.strip()]

    if dataset == "re1" and args.ensure_splits:
        create_splits(data_root=data_root, splits_dir=splits_dir, force=False)
        val_ids, test_ids = load_split_ids(splits_dir)
    elif dataset == "re2":
        val_ids, test_ids = load_re2_split_ids(splits_dir)
    else:
        val_ids, test_ids = load_split_ids(splits_dir)
    membership = {cid: "validation" for cid in val_ids}
    membership.update({cid: "test" for cid in test_ids})

    by_id = index_cases(data_root, dataset)
    if args.case_ids:
        ordered_ids = [c.strip() for c in args.case_ids.split(",") if c.strip()]
    else:
        ordered_ids = sorted(membership.keys())
    if args.limit is not None:
        ordered_ids = ordered_ids[: args.limit]

    total_cases = len(ordered_ids)
    total_jobs = total_cases * len(algorithms)
    already = count_completed(raw_dir, ordered_ids, algorithms)
    append_progress(
        progress_path,
        f"START dataset={dataset} cases={total_cases} algorithms={algorithms} "
        f"already_complete_cases={already}/{total_cases} force={args.force}",
    )
    print(
        f"[run] dataset={dataset} cases={total_cases} algos={algorithms} "
        f"already_complete={already}/{total_cases} raw_dir={raw_dir}"
    )

    config = PreprocessConfig(data_root=data_root, metric_level="service")
    completed_cases = already
    jobs_done = 0

    for i, case_id in enumerate(ordered_ids, start=1):
        if case_id not in by_id:
            append_progress(progress_path, f"MISSING case_id={case_id}")
            print(f"[run] MISSING {case_id}")
            continue

        split = membership[case_id]
        # Skip whole case early if all algo files exist.
        if (
            not args.force
            and all(result_path(raw_dir, case_id, a).exists() for a in algorithms)
        ):
            jobs_done += len(algorithms)
            print(f"[{i}/{total_cases}] SKIP (complete) {case_id} split={split}")
            continue

        case = by_id[case_id]
        t_case = time.perf_counter()
        prepared = prepare_case(case, config=config, verbose=False)
        statuses = []
        for algo in algorithms:
            status = run_one_algorithm(
                prepared, case_id, split, algo, raw_dir, force=args.force
            )
            statuses.append(f"{algo}:{status}")
            jobs_done += 1

        case_complete = all(result_path(raw_dir, case_id, a).exists() for a in algorithms)
        if case_complete:
            completed_cases = count_completed(raw_dir, ordered_ids, algorithms)

        elapsed = time.perf_counter() - t_case
        msg = (
            f"CASE {i}/{total_cases} id={case_id} split={split} "
            f"statuses={{{', '.join(statuses)}}} "
            f"case_s={elapsed:.1f} complete_cases={completed_cases}/{total_cases}"
        )
        append_progress(progress_path, msg)
        print(f"[{i}/{total_cases}] {case_id} ({split}) {statuses} {elapsed:.1f}s "
              f"progress={completed_cases}/{total_cases}")

    append_progress(
        progress_path,
        f"END complete_cases={count_completed(raw_dir, ordered_ids, algorithms)}/{total_cases}",
    )
    print("[run] finished (checkpointed). Summarize VALIDATION only via summarize script.")


if __name__ == "__main__":
    main()
