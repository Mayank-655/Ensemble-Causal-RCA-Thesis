"""
Load and inventory RCAEval RE1 failure cases.

Phase 1 goal: discover on-disk layout, count cases per system/fault,
and print enough structure that later preprocessing can rely on it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd


# RE1 systems as they appear after download_re1*_dataset().
RE1_SYSTEMS = ("RE1-OB", "RE1-SS", "RE1-TT")
SYSTEM_LABELS = {
    "RE1-OB": "Online Boutique",
    "RE1-SS": "Sock Shop",
    "RE1-TT": "Train Ticket",
}


@dataclass
class CasePaths:
    """Filesystem pointers for a single RE1 failure case."""

    system: str
    case_dir: Path
    inject_time_path: Path
    metrics_path: Path
    metrics_format: str  # 'csv' | 'json'


def _find_metrics_file(case_dir: Path) -> Optional[Tuple[Path, str]]:
    """
    Locate the metrics file for a case.

    Why: RCAEval has shipped more than one on-disk layout over time
    (data.csv / simple_metrics.csv / metrics.json). We probe in a stable order
    and record which format we found so loaders stay explicit.
    """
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


def discover_cases(data_root: Path) -> List[CasePaths]:
    """
    Walk ``data_root`` and return every RE1 case that has inject_time + metrics.

    Prints progress so Phase 1 inspection is easy to sanity-check by eye.
    """
    data_root = Path(data_root)
    cases: List[CasePaths] = []

    if not data_root.exists():
        print(f"[discover] data_root does not exist yet: {data_root.resolve()}")
        return cases

    for system in RE1_SYSTEMS:
        system_dir = data_root / system
        if not system_dir.exists():
            print(f"[discover] missing system folder: {system_dir}")
            continue

        # Case dirs are nested; inject_time.txt is the reliable leaf marker.
        inject_files = sorted(system_dir.rglob("inject_time.txt"))
        print(f"[discover] {system} ({SYSTEM_LABELS[system]}): "
              f"{len(inject_files)} inject_time.txt files under {system_dir}")

        for inject_path in inject_files:
            case_dir = inject_path.parent
            found = _find_metrics_file(case_dir)
            if found is None:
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

    print(f"[discover] total usable cases: {len(cases)}")
    return cases


def read_inject_time(path: Path) -> int:
    """Read the fault-injection Unix timestamp from inject_time.txt."""
    text = path.read_text(encoding="utf-8").strip().splitlines()[0].strip()
    return int(text)


def load_metrics(case: CasePaths) -> pd.DataFrame:
    """
    Load metrics for one case into a DataFrame with a ``time`` column.

    Why a dedicated loader: JSON vs CSV layouts differ; centralizing this
    keeps preprocessing free of format branching.
    """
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
    """
    Estimate sampling interval from consecutive ``time`` differences.

    Returns median delta in seconds, or None if not enough points.
    """
    if len(df) < 3 or "time" not in df.columns:
        return None
    times = df["time"].astype(float).sort_values().to_numpy()
    diffs = times[1 : 1 + n_diffs] - times[:n_diffs]
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return None
    return float(pd.Series(diffs).median())


def parse_case_name(case: CasePaths) -> Dict[str, str]:
    """
    Best-effort parse of service / fault / instance from directory names.

    RCAEval naming is typically ``{benchmark}_{service}_{fault}_{instance}``
    or nested ``service_fault/case``. We record relative path pieces for EDA
    even when parsing is imperfect.
    """
    rel = str(case.case_dir).replace("\\", "/")
    parts = Path(case.case_dir).parts
    return {
        "system": case.system,
        "case_dir_name": case.case_dir.name,
        "parent_name": case.case_dir.parent.name,
        "relative": rel,
        "metrics_format": case.metrics_format,
    }


def summarize_inventory(cases: Iterable[CasePaths], sample_per_system: int = 1) -> pd.DataFrame:
    """
    Build a per-case inventory table and print aggregate counts.

    Also loads a small sample of cases to report shape, granularity, and
    inject_time placement — enough for Phase 1 without reading all 375 fully.
    """
    rows: List[Dict[str, Any]] = []
    for case in cases:
        meta = parse_case_name(case)
        meta["inject_time"] = read_inject_time(case.inject_time_path)
        meta["metrics_path"] = str(case.metrics_path)
        rows.append(meta)

    inventory = pd.DataFrame(rows)
    if inventory.empty:
        print("[inventory] empty — nothing to summarize")
        return inventory

    print("\n=== Cases per system ===")
    print(inventory["system"].value_counts().to_string())

    print("\n=== Metrics format counts ===")
    print(inventory["metrics_format"].value_counts().to_string())

    print("\n=== Sample case inspection ===")
    for system in RE1_SYSTEMS:
        subset = [c for c in cases if c.system == system][:sample_per_system]
        for case in subset:
            df = load_metrics(case)
            inject = read_inject_time(case.inject_time_path)
            gran = infer_native_granularity_seconds(df)
            n_pre = int((df["time"] < inject).sum())
            n_post = int((df["time"] >= inject).sum())
            print(
                f"\n[{system}] {case.case_dir}\n"
                f"  metrics={case.metrics_path.name} shape={df.shape}\n"
                f"  inject_time={inject}\n"
                f"  rows_pre_inject={n_pre} rows_post_inject={n_post}\n"
                f"  estimated_native_granularity_sec={gran}\n"
                f"  columns_head={list(df.columns[:8])} ..."
            )

    return inventory


def main(data_root: Path | str = Path("data") / "RE1") -> None:
    """CLI entry for Phase 1 inspection."""
    data_root = Path(data_root)
    print(f"[phase1] inspecting RE1 under {data_root.resolve()}")
    cases = discover_cases(data_root)
    inventory = summarize_inventory(cases)
    out = Path("results") / "re1_inventory.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not inventory.empty:
        inventory.to_csv(out, index=False)
        print(f"\n[phase1] wrote {out} ({len(inventory)} rows)")
    else:
        print("\n[phase1] no inventory written (download may still be running)")


if __name__ == "__main__":
    main()
