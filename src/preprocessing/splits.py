"""
Create and load stratified validation/test splits for RE1.

The split is fixed by RANDOM_SEED so all later experiments (baselines, ensemble
weight search, final test evaluation) share the same case assignments.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from .load_re1 import CasePaths, discover_cases
from .pipeline import parse_root_cause_from_path

# Documented fixed seed for the entire thesis experimental protocol.
RANDOM_SEED = 42
VAL_FRACTION = 0.70
N_FOLDS = 5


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


def build_case_table(data_root: Path) -> List[dict]:
    """Discover all RE1 cases and attach system / fault / service labels."""
    data_root = Path(data_root)
    rows: List[dict] = []
    for case in discover_cases(data_root):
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
