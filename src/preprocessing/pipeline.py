"""
End-to-end preprocessing for one RE1 failure case.

Steps mirror RCAEval's evaluation harness where documented, then apply the
thesis-specific service-level aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .config import PreprocessConfig
from .load_re1 import CasePaths, load_metrics, read_inject_time
from .service_level import to_service_level


@dataclass
class PreparedCase:
    """Preprocessed tensors + labels for one failure case."""

    system: str
    case_dir: Path
    root_service: str
    root_fault: str
    inject_time: int
    data: pd.DataFrame  # includes time + service-level metrics
    n_rows_pre: int
    n_rows_post: int


def parse_root_cause_from_path(case_dir: Path) -> Tuple[str, str]:
    """
    Parse ``{service}_{fault}`` from the parent folder of a case instance.

    Example: ``.../RE1-SS/carts_cpu/1`` → (``carts``, ``cpu``).
    Train Ticket services contain hyphens, so we split on the *last* underscore.
    """
    label = case_dir.parent.name  # e.g. carts_cpu or ts-auth-service_delay
    if "_" not in label:
        raise ValueError(f"Cannot parse root cause from folder name: {label}")
    service, fault = label.rsplit("_", 1)
    return service, fault


def apply_missing_value_policy(df: pd.DataFrame, fill_method: str) -> pd.DataFrame:
    """
    Handle inf/NaN the same way RCAEval main.py does by default.

    ``ffill_zero``: replace ±inf with NaN, forward-fill, then fill remaining with 0.
    """
    out = df.replace([np.inf, -np.inf], np.nan)
    if fill_method == "ffill_zero":
        out = out.ffill().fillna(0)
    elif fill_method == "zero":
        out = out.fillna(0)
    else:
        raise ValueError(f"Unknown fill_method: {fill_method}")
    return out


def window_around_inject(
    df: pd.DataFrame,
    inject_time: int,
    points_per_side: int,
) -> Tuple[pd.DataFrame, int, int]:
    """
    Keep ``points_per_side`` rows before and after inject_time (RCAEval style).

    Returns the concatenated window plus how many pre/post rows were actually found.
    """
    if "time" not in df.columns:
        raise ValueError("window_around_inject requires a time column")
    pre = df[df["time"] < inject_time].tail(points_per_side)
    post = df[df["time"] >= inject_time].head(points_per_side)
    windowed = pd.concat([pre, post], ignore_index=True)
    return windowed, len(pre), len(post)


def drop_latency_50_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop raw latency-50 columns when present (RCAEval prefers latency-90)."""
    keep = [c for c in df.columns if not str(c).endswith("_latency-50")]
    return df.loc[:, keep]


def maybe_resample(df: pd.DataFrame, rule: Optional[str]) -> pd.DataFrame:
    """
    Optionally resample to a coarser grid.

    First-pass default is ``rule=None`` (native granularity). When set, uses mean
    aggregation on a datetime index derived from Unix ``time``.
    """
    if rule is None:
        return df
    tmp = df.copy()
    tmp["time"] = pd.to_datetime(tmp["time"], unit="s")
    tmp = tmp.set_index("time").resample(rule).mean().ffill().fillna(0)
    tmp = tmp.reset_index()
    tmp["time"] = tmp["time"].astype("int64") // 10**9
    return tmp


def maybe_normalize(df: pd.DataFrame, enabled: bool) -> pd.DataFrame:
    """Z-score each metric column (leave ``time`` unchanged)."""
    if not enabled:
        return df
    out = df.copy()
    for c in out.columns:
        if c == "time":
            continue
        std = out[c].std()
        if std == 0 or np.isnan(std):
            out[c] = 0.0
        else:
            out[c] = (out[c] - out[c].mean()) / std
    return out


def drop_constant_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove metrics that never change in the window (undefined for causal tests)."""
    keep = ["time"] if "time" in df.columns else []
    for c in df.columns:
        if c == "time":
            continue
        if df[c].nunique(dropna=False) > 1:
            keep.append(c)
    return df.loc[:, keep]


def prepare_case(
    case: CasePaths,
    config: Optional[PreprocessConfig] = None,
    verbose: bool = True,
) -> PreparedCase:
    """
    Full preprocessing pipeline for a single RE1 case.

    Order:
      1. Load metrics + inject_time + ground-truth from path
      2. Optional latency-50 drop
      3. Missing-value policy
      4. Window around inject_time
      5. Optional resample
      6. Service-level aggregation
      7. Drop constant columns
      8. Optional normalize
    """
    config = config or PreprocessConfig()
    root_service, root_fault = parse_root_cause_from_path(case.case_dir)
    inject_time = read_inject_time(case.inject_time_path)
    raw = load_metrics(case)

    if verbose:
        print(f"\n[prepare] {case.system} {case.case_dir}")
        print(f"  root_cause={root_service}/{root_fault} inject_time={inject_time}")
        print(f"  raw_shape={raw.shape}")

    data = raw
    if config.drop_latency_50:
        data = drop_latency_50_columns(data)
    data = apply_missing_value_policy(data, config.fill_method)

    points = config.expected_points_per_side()
    data, n_pre, n_post = window_around_inject(data, inject_time, points)
    if verbose:
        print(
            f"  window: points_per_side={points} "
            f"(~{config.approximate_wall_clock_minutes():.1f} min wall-clock) "
            f"got_pre={n_pre} got_post={n_post}"
        )

    data = maybe_resample(data, config.resample_rule)
    if config.metric_level == "service":
        data = to_service_level(data, verbose=verbose)
    elif config.metric_level == "raw":
        if verbose:
            print("[prepare] metric_level=raw (no service aggregation)")
    else:
        raise ValueError(f"Unknown metric_level: {config.metric_level}")
    data = drop_constant_metric_columns(data)
    data = maybe_normalize(data, config.normalize)

    if verbose:
        print(f"  final_shape={data.shape} columns_head={list(data.columns[:8])}")

    return PreparedCase(
        system=case.system,
        case_dir=case.case_dir,
        root_service=root_service,
        root_fault=root_fault,
        inject_time=inject_time,
        data=data,
        n_rows_pre=n_pre,
        n_rows_post=n_post,
    )
