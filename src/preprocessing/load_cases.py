"""
Discover and load RCAEval failure cases (RE1, RE2, …).

Shared loader for metric-only preprocessing. Dataset-specific system lists and
exclusion rules live here so RE1 and RE2 share one code path.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

RE1_SYSTEMS = ("RE1-OB", "RE1-SS", "RE1-TT")
RE2_SYSTEMS = ("RE2-OB", "RE2-SS", "RE2-TT")
RE3_SYSTEMS = ("RE3-OB", "RE3-SS", "RE3-TT")

SYSTEM_LABELS = {
    "RE1-OB": "Online Boutique",
    "RE1-SS": "Sock Shop",
    "RE1-TT": "Train Ticket",
    "RE2-OB": "Online Boutique",
    "RE2-SS": "Sock Shop",
    "RE2-TT": "Train Ticket",
    "RE3-OB": "Online Boutique",
    "RE3-SS": "Sock Shop",
    "RE3-TT": "Train Ticket",
}

# Bundled demo case in RE2 — not part of the official 270-case benchmark.
RE2_EXCLUDE_CASE_DIR_NAMES = frozenset({"multi-source-data"})


@dataclass
class CasePaths:
    """Filesystem pointers for a single failure case."""

    system: str
    case_dir: Path
    inject_time_path: Path
    metrics_path: Path
    metrics_format: str  # 'csv' | 'json'


def systems_for_data_root(data_root: Path) -> Tuple[str, ...]:
    """Infer benchmark systems from the dataset root folder name."""
    name = Path(data_root).name.upper()
    if name == "RE1":
        return RE1_SYSTEMS
    if name == "RE2":
        return RE2_SYSTEMS
    if name == "RE3":
        return RE3_SYSTEMS
    raise ValueError(f"Unknown data_root (expected RE1/RE2/RE3): {data_root}")


def _find_metrics_file(case_dir: Path) -> Optional[Tuple[Path, str]]:
    candidates = [
        (case_dir / "data.csv", "csv"),
        (case_dir / "simple_metrics.csv", "csv"),
        (case_dir / "metrics.csv", "csv"),
        (case_dir / "metrics.json", "json"),
    ]
    for path, fmt in candidates:
        if path.exists():
            return path, fmt
    return None


def discover_cases(
    data_root: Path,
    systems: Optional[Sequence[str]] = None,
    exclude_case_dir_names: Optional[frozenset[str]] = None,
    verbose: bool = True,
) -> List[CasePaths]:
    """
    Walk ``data_root`` and return every case with inject_time + metrics.

    Args:
        data_root: e.g. ``data/RE1`` or ``data/RE2``.
        systems: Override system folder names; defaults from ``data_root.name``.
        exclude_case_dir_names: Skip case instance dirs with these names
            (RE2: ``multi-source-data`` demo bundle).
    """
    data_root = Path(data_root)
    if systems is None:
        systems = systems_for_data_root(data_root)
    exclude = exclude_case_dir_names or frozenset()
    if data_root.name.upper() == "RE2" and not exclude:
        exclude = RE2_EXCLUDE_CASE_DIR_NAMES

    cases: List[CasePaths] = []
    if not data_root.exists():
        if verbose:
            print(f"[discover] data_root does not exist yet: {data_root.resolve()}")
        return cases

    for system in systems:
        system_dir = data_root / system
        if not system_dir.exists():
            if verbose:
                print(f"[discover] missing system folder: {system_dir}")
            continue

        inject_files = sorted(system_dir.rglob("inject_time.txt"))
        if verbose:
            label = SYSTEM_LABELS.get(system, system)
            print(
                f"[discover] {system} ({label}): "
                f"{len(inject_files)} inject_time.txt files under {system_dir}"
            )

        for inject_path in inject_files:
            case_dir = inject_path.parent
            if case_dir.name in exclude:
                if verbose:
                    print(f"[discover] SKIP excluded case dir: {case_dir}")
                continue
            found = _find_metrics_file(case_dir)
            if found is None:
                if verbose:
                    print(f"[discover] WARNING: no metrics file in {case_dir}")
                continue
            metrics_path, metrics_format = found
            cases.append(
                CasePaths(
                    system=system,
                    case_dir=case_dir,
                    inject_time_path=inject_path,
                    metrics_path=metrics_path,
                    metrics_format=metrics_format,
                )
            )

    if verbose:
        print(f"[discover] total usable cases: {len(cases)}")
    return cases


def read_inject_time(path: Path) -> int:
    text = path.read_text(encoding="utf-8").strip().splitlines()[0].strip()
    return int(text)


def load_metrics(case: CasePaths) -> pd.DataFrame:
    if case.metrics_format == "csv":
        df = pd.read_csv(case.metrics_path)
    elif case.metrics_format == "json":
        raw: Any = json.loads(case.metrics_path.read_text(encoding="utf-8"))
        df = pd.DataFrame(raw)
    else:
        raise ValueError(f"Unknown metrics format: {case.metrics_format}")

    if "time" not in df.columns and "Time" in df.columns:
        df = df.rename(columns={"Time": "time"})
    if "time" not in df.columns:
        raise ValueError(f"No time column in {case.metrics_path}")
    return df


def infer_native_granularity_seconds(df: pd.DataFrame, n_diffs: int = 50) -> Optional[float]:
    if len(df) < 3 or "time" not in df.columns:
        return None
    times = df["time"].astype(float).sort_values().to_numpy()
    diffs = times[1 : 1 + n_diffs] - times[:n_diffs]
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return None
    return float(pd.Series(diffs).median())
