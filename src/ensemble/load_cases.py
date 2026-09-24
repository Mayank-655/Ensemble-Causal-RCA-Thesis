"""Load per-case baseline rankings from results/raw (validation only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Set

from src.ensemble.combine import ALGORITHMS
from src.ensemble.weights import CaseBundle
from src.preprocessing.splits import (
    case_id_to_safe_stem,
    load_combined_split_ids,
    load_split_ids,
)


def load_validation_bundles(
    raw_dir: Path = Path("results") / "raw",
    splits_dir: Path = Path("data") / "splits",
    combined: bool = True,
) -> Dict[str, CaseBundle]:
    """
    Build case_id -> CaseBundle for validation cases with all 3 algos.

    When ``combined=True`` (default), uses the combined validation pool
    (RE1 val + RE2 val). Hard-skips test-set cases.
    """
    if combined:
        val_ids, test_ids = load_combined_split_ids(splits_dir)
    else:
        val_ids, test_ids = load_split_ids(splits_dir)
    val_set: Set[str] = set(val_ids)
    test_set: Set[str] = set(test_ids)
    raw_dir = Path(raw_dir)

    rankings: Dict[str, Dict[str, List[str]]] = {}
    meta: Dict[str, dict] = {}

    for case_id in sorted(val_set):
        stem = case_id_to_safe_stem(case_id)
        per_algo: Dict[str, List[str]] = {}
        for algo in ALGORITHMS:
            path = raw_dir / f"{stem}__{algo}.json"
            if not path.exists():
                break
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("split") == "test" or case_id in test_set:
                break
            if data.get("case_id") not in val_set:
                break
            per_algo[algo] = list(data["ranked_services"])
            meta[case_id] = data
        if len(per_algo) == len(ALGORITHMS):
            rankings[case_id] = per_algo

    bundles: Dict[str, CaseBundle] = {}
    for case_id, ranked in rankings.items():
        m = meta[case_id]
        bundles[case_id] = CaseBundle(
            case_id=case_id,
            root_service=m["root_service"],
            root_fault=m["root_fault"],
            system=m["system"],
            ranked_by_algo=ranked,
        )
    return bundles


def load_test_bundles(
    raw_dir: Path = Path("results") / "raw",
    splits_dir: Path = Path("data") / "splits",
    combined: bool = True,
) -> Dict[str, CaseBundle]:
    """
    Build case_id -> CaseBundle for test cases with all 3 algos.

    When ``combined=True`` (default), uses the combined test pool
    (RE1 test + RE2 test). Hard-skips validation cases.
    """
    if combined:
        val_ids, test_ids = load_combined_split_ids(splits_dir)
    else:
        val_ids, test_ids = load_split_ids(splits_dir)
    val_set: Set[str] = set(val_ids)
    test_set: Set[str] = set(test_ids)
    raw_dir = Path(raw_dir)

    rankings: Dict[str, Dict[str, List[str]]] = {}
    meta: Dict[str, dict] = {}

    for case_id in sorted(test_set):
        stem = case_id_to_safe_stem(case_id)
        per_algo: Dict[str, List[str]] = {}
        for algo in ALGORITHMS:
            path = raw_dir / f"{stem}__{algo}.json"
            if not path.exists():
                break
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("split") != "test" or case_id in val_set:
                break
            if data.get("case_id") not in test_set:
                break
            per_algo[algo] = list(data["ranked_services"])
            meta[case_id] = data
        if len(per_algo) == len(ALGORITHMS):
            rankings[case_id] = per_algo

    bundles: Dict[str, CaseBundle] = {}
    for case_id, ranked in rankings.items():
        m = meta[case_id]
        bundles[case_id] = CaseBundle(
            case_id=case_id,
            root_service=m["root_service"],
            root_fault=m["root_fault"],
            system=m["system"],
            ranked_by_algo=ranked,
        )
    return bundles


def subset_bundles(
    bundles: Dict[str, CaseBundle],
    case_ids: Iterable[str],
) -> List[CaseBundle]:
    """Return bundles for the given IDs (skip missing)."""
    out: List[CaseBundle] = []
    for cid in case_ids:
        if cid in bundles:
            out.append(bundles[cid])
    return out
