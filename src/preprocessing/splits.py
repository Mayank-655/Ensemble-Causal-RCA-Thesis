"""
Create and load stratified validation/test splits for RE1, RE2, and combined pools.

RE1 splits are frozen once created. RE2 gets an independent split (same seed/method).
Combined pools merge RE1 validation + RE2 validation (and test + test) for ensemble CV.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from .load_cases import RE2_SYSTEMS, CasePaths, discover_cases as discover_dataset_cases
from .load_re1 import discover_cases as discover_re1_cases
from .pipeline import parse_root_cause_from_path

# Documented fixed seed for the entire thesis experimental protocol.
RANDOM_SEED = 42
VAL_FRACTION = 0.70
N_FOLDS = 5

RE1_EXPECTED_CASES = 375
RE2_EXPECTED_CASES = 270


def case_id_from_paths(case: CasePaths, data_root: Path) -> str:
    """
    Stable case ID relative to the RE1 root, using forward slashes.

    Example: ``RE1-OB/adservice_cpu/1``
    """
    rel = case.case_dir.resolve().relative_to(Path(data_root).resolve())
    return rel.as_posix()


def case_id_to_safe_stem(case_id: str) -> str:
    """Filesystem-safe stem for per-case result filenames."""
    return case_id.replace("/", "__").replace("\\", "__")


def build_case_table(
    data_root: Path,
    discover_fn=None,
) -> List[dict]:
    """Discover all cases under ``data_root`` and attach stratification labels."""
    data_root = Path(data_root)
    discover = discover_fn or discover_re1_cases
    rows: List[dict] = []
    for case in discover(data_root):
        service, fault = parse_root_cause_from_path(case.case_dir)
        rows.append(
            {
                "case_id": case_id_from_paths(case, data_root),
                "system": case.system,
                "service": service,
                "fault": fault,
                "stratum": f"{case.system}|{fault}",
                "case": case,
            }
        )
    rows.sort(key=lambda r: r["case_id"])
    return rows


def build_re2_case_table(data_root: Path = Path("data") / "RE2") -> List[dict]:
    """Discover RE2 cases, excluding the bundled multi-source-data demo."""
    def _discover(root: Path):
        return discover_dataset_cases(root, systems=RE2_SYSTEMS)

    return build_case_table(data_root, discover_fn=_discover)


def _write_id_list(path: Path, ids: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(ids) + ("\n" if ids else ""), encoding="utf-8")


def _count_by(rows: Sequence[dict], key: str) -> Dict[str, int]:
    return dict(sorted(Counter(r[key] for r in rows).items()))


def _count_stratum(rows: Sequence[dict]) -> Dict[str, int]:
    return dict(sorted(Counter(r["stratum"] for r in rows).items()))


def create_splits(
    data_root: Path = Path("data") / "RE1",
    splits_dir: Path = Path("data") / "splits",
    seed: int = RANDOM_SEED,
    val_fraction: float = VAL_FRACTION,
    n_folds: int = N_FOLDS,
    force: bool = False,
) -> dict:
    """
    Create 70/30 val/test split + 5 stratified validation folds.

    Stratification key = ``system|fault`` so each system and fault type keeps
    proportional representation in validation, test, and each CV fold.

    Returns a metadata dict that is also written to ``split_manifest.json``.
    """
    splits_dir = Path(splits_dir)
    val_path = splits_dir / "validation_ids.txt"
    test_path = splits_dir / "test_ids.txt"
    folds_path = splits_dir / "validation_folds.json"
    manifest_path = splits_dir / "split_manifest.json"

    if (
        not force
        and val_path.exists()
        and test_path.exists()
        and folds_path.exists()
        and manifest_path.exists()
    ):
        print(f"[splits] already exist under {splits_dir.resolve()} — leaving unchanged")
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    rows = build_case_table(data_root)
    if len(rows) != 375:
        print(f"[splits] WARNING: expected 375 RE1 cases, found {len(rows)}")

    X = list(range(len(rows)))
    y = [r["stratum"] for r in rows]

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=val_fraction,
        random_state=seed,
    )
    val_idx, test_idx = next(splitter.split(X, y))
    val_rows = [rows[i] for i in sorted(val_idx)]
    test_rows = [rows[i] for i in sorted(test_idx)]

    val_ids = [r["case_id"] for r in val_rows]
    test_ids = [r["case_id"] for r in test_rows]

    # 5-fold CV on validation only (not used until ensemble weight search).
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    val_y = [r["stratum"] for r in val_rows]
    folds = []
    for fold_id, (tr, te) in enumerate(skf.split(list(range(len(val_rows))), val_y)):
        folds.append(
            {
                "fold": fold_id,
                "train_ids": [val_rows[i]["case_id"] for i in sorted(tr)],
                "holdout_ids": [val_rows[i]["case_id"] for i in sorted(te)],
            }
        )

    _write_id_list(val_path, val_ids)
    _write_id_list(test_path, test_ids)
    folds_path.write_text(json.dumps({"seed": seed, "n_folds": n_folds, "folds": folds}, indent=2), encoding="utf-8")

    manifest = {
        "seed": seed,
        "val_fraction": val_fraction,
        "n_folds": n_folds,
        "stratify_by": "system|fault",
        "n_total": len(rows),
        "n_validation": len(val_ids),
        "n_test": len(test_ids),
        "validation_by_system": _count_by(val_rows, "system"),
        "test_by_system": _count_by(test_rows, "system"),
        "validation_by_fault": _count_by(val_rows, "fault"),
        "test_by_fault": _count_by(test_rows, "fault"),
        "validation_by_stratum": _count_stratum(val_rows),
        "test_by_stratum": _count_stratum(test_rows),
        "paths": {
            "validation_ids": str(val_path.as_posix()),
            "test_ids": str(test_path.as_posix()),
            "validation_folds": str(folds_path.as_posix()),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"[splits] wrote validation={len(val_ids)} test={len(test_ids)} "
        f"folds={n_folds} seed={seed} -> {splits_dir}"
    )
    return manifest


def _stratified_val_test_split(
    rows: List[dict],
    seed: int,
    val_fraction: float,
) -> Tuple[List[dict], List[dict]]:
    X = list(range(len(rows)))
    y = [r["stratum"] for r in rows]
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=val_fraction,
        random_state=seed,
    )
    val_idx, test_idx = next(splitter.split(X, y))
    val_rows = [rows[i] for i in sorted(val_idx)]
    test_rows = [rows[i] for i in sorted(test_idx)]
    return val_rows, test_rows


def _stratified_kfolds(
    val_rows: List[dict],
    seed: int,
    n_folds: int,
) -> List[dict]:
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    val_y = [r["stratum"] for r in val_rows]
    folds = []
    for fold_id, (tr, te) in enumerate(skf.split(list(range(len(val_rows))), val_y)):
        folds.append(
            {
                "fold": fold_id,
                "train_ids": [val_rows[i]["case_id"] for i in sorted(tr)],
                "holdout_ids": [val_rows[i]["case_id"] for i in sorted(te)],
            }
        )
    return folds


def create_re2_splits(
    data_root: Path = Path("data") / "RE2",
    splits_dir: Path = Path("data") / "splits",
    seed: int = RANDOM_SEED,
    val_fraction: float = VAL_FRACTION,
    force: bool = False,
) -> dict:
    """
    Independent 70/30 RE2 val/test split (does not touch RE1 split files).

    Excludes ``multi-source-data`` demo cases. Stratify key = ``system|fault``.
    """
    splits_dir = Path(splits_dir)
    val_path = splits_dir / "re2_validation_ids.txt"
    test_path = splits_dir / "re2_test_ids.txt"
    manifest_path = splits_dir / "re2_split_manifest.json"

    if not force and val_path.exists() and test_path.exists() and manifest_path.exists():
        print(f"[splits] RE2 splits already exist under {splits_dir} — leaving unchanged")
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    rows = build_re2_case_table(data_root)
    if len(rows) != RE2_EXPECTED_CASES:
        raise RuntimeError(
            f"Expected {RE2_EXPECTED_CASES} RE2 cases, found {len(rows)} "
            f"(download all systems and exclude multi-source-data)"
        )

    val_rows, test_rows = _stratified_val_test_split(rows, seed, val_fraction)
    val_ids = [r["case_id"] for r in val_rows]
    test_ids = [r["case_id"] for r in test_rows]

    _write_id_list(val_path, val_ids)
    _write_id_list(test_path, test_ids)

    manifest = {
        "dataset": "RE2",
        "seed": seed,
        "val_fraction": val_fraction,
        "stratify_by": "system|fault",
        "excluded_case_dirs": ["multi-source-data"],
        "n_total": len(rows),
        "n_validation": len(val_ids),
        "n_test": len(test_ids),
        "validation_by_system": _count_by(val_rows, "system"),
        "test_by_system": _count_by(test_rows, "system"),
        "validation_by_fault": _count_by(val_rows, "fault"),
        "test_by_fault": _count_by(test_rows, "fault"),
        "validation_by_stratum": _count_stratum(val_rows),
        "test_by_stratum": _count_stratum(test_rows),
        "paths": {
            "validation_ids": str(val_path.as_posix()),
            "test_ids": str(test_path.as_posix()),
        },
        "note": (
            "Independent split from RE1. RE1 validation/test IDs were never "
            "reshuffled or reused."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[splits] RE2 wrote validation={len(val_ids)} test={len(test_ids)} "
        f"seed={seed} -> {splits_dir}"
    )
    return manifest


def create_combined_splits(
    splits_dir: Path = Path("data") / "splits",
    seed: int = RANDOM_SEED,
    n_folds: int = N_FOLDS,
    force: bool = False,
) -> dict:
    """
    Merge RE1 validation + RE2 validation (and test + test).

    Writes fresh 5-fold CV on the combined validation pool only.
    Does not modify RE1's original split files or validation_folds.json.
    """
    splits_dir = Path(splits_dir)
    combined_val_path = splits_dir / "combined_validation_ids.txt"
    combined_test_path = splits_dir / "combined_test_ids.txt"
    combined_folds_path = splits_dir / "combined_validation_folds.json"
    manifest_path = splits_dir / "combined_split_manifest.json"

    if (
        not force
        and combined_val_path.exists()
        and combined_test_path.exists()
        and combined_folds_path.exists()
        and manifest_path.exists()
    ):
        print(f"[splits] combined splits already exist — leaving unchanged")
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    re1_val, re1_test = load_split_ids(splits_dir)
    re2_val, re2_test = load_re2_split_ids(splits_dir)

    combined_val = sorted(re1_val + re2_val)
    combined_test = sorted(re1_test + re2_test)

    if len(combined_val) != 451:
        raise RuntimeError(
            f"Expected 451 combined validation cases, got {len(combined_val)} "
            f"(RE1={len(re1_val)} RE2={len(re2_val)})"
        )
    if len(combined_test) != 194:
        raise RuntimeError(
            f"Expected 194 combined test cases, got {len(combined_test)} "
            f"(RE1={len(re1_test)} RE2={len(re2_test)})"
        )

    # Build stratum labels for combined validation CV folds.
    re2_rows = {r["case_id"]: r for r in build_re2_case_table()}
    re1_rows = {r["case_id"]: r for r in build_case_table(Path("data") / "RE1")}
    all_rows = {**re1_rows, **re2_rows}
    val_rows = [all_rows[cid] for cid in combined_val]
    folds = _stratified_kfolds(val_rows, seed, n_folds)

    _write_id_list(combined_val_path, combined_val)
    _write_id_list(combined_test_path, combined_test)
    combined_folds_path.write_text(
        json.dumps(
            {
                "seed": seed,
                "n_folds": n_folds,
                "n_validation": len(combined_val),
                "note": (
                    "Fresh 5-fold CV on RE1 validation (262) + RE2 validation. "
                    "RE1 validation_folds.json is preserved for reference only."
                ),
                "folds": folds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    manifest = {
        "seed": seed,
        "n_folds": n_folds,
        "stratify_by": "system|fault",
        "re1_validation": len(re1_val),
        "re1_test": len(re1_test),
        "re2_validation": len(re2_val),
        "re2_test": len(re2_test),
        "n_combined_validation": len(combined_val),
        "n_combined_test": len(combined_test),
        "combined_validation_by_system": _count_by(val_rows, "system"),
        "combined_validation_by_fault": _count_by(val_rows, "fault"),
        "paths": {
            "combined_validation_ids": str(combined_val_path.as_posix()),
            "combined_test_ids": str(combined_test_path.as_posix()),
            "combined_validation_folds": str(combined_folds_path.as_posix()),
        },
        "analysis_rule": (
            "Ensemble weight search and CV use combined_validation only. "
            "Combined test (RE1 test + RE2 test) is locked until one final evaluation."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[splits] combined validation={len(combined_val)} test={len(combined_test)} "
        f"folds={n_folds} seed={seed}"
    )
    return manifest


def load_re2_split_ids(splits_dir: Path = Path("data") / "splits") -> Tuple[List[str], List[str]]:
    """Load RE2 validation and test case ID lists."""
    splits_dir = Path(splits_dir)
    val = [
        line.strip()
        for line in (splits_dir / "re2_validation_ids.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    test = [
        line.strip()
        for line in (splits_dir / "re2_test_ids.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return val, test


def load_combined_split_ids(
    splits_dir: Path = Path("data") / "splits",
) -> Tuple[List[str], List[str]]:
    """Load combined validation and test case ID lists."""
    splits_dir = Path(splits_dir)
    val = [
        line.strip()
        for line in (splits_dir / "combined_validation_ids.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    test = [
        line.strip()
        for line in (splits_dir / "combined_test_ids.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return val, test


def load_split_ids(splits_dir: Path = Path("data") / "splits") -> Tuple[List[str], List[str]]:
    """Load validation and test case ID lists."""
    splits_dir = Path(splits_dir)
    val = [
        line.strip()
        for line in (splits_dir / "validation_ids.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    test = [
        line.strip()
        for line in (splits_dir / "test_ids.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return val, test


def split_membership(
    case_id: str,
    val_ids: Sequence[str],
    test_ids: Sequence[str],
) -> str:
    """Return ``validation`` or ``test`` for a case ID."""
    if case_id in set(val_ids):
        return "validation"
    if case_id in set(test_ids):
        return "test"
    raise KeyError(f"case_id not in any split: {case_id}")
