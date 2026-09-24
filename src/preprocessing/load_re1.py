"""
RE1 case discovery — thin wrapper over the shared loader.

Kept for backward compatibility with existing scripts and imports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd

from .load_cases import (
    RE1_SYSTEMS,
    SYSTEM_LABELS,
    CasePaths,
    discover_cases as _discover_cases,
    infer_native_granularity_seconds,
    load_metrics,
    read_inject_time,
)


def discover_cases(data_root: Path) -> List[CasePaths]:
    """Discover RE1 cases under ``data_root`` (default layout)."""
    return _discover_cases(data_root, systems=RE1_SYSTEMS, exclude_case_dir_names=frozenset())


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
