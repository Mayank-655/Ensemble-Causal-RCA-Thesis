"""
Aggregate raw RE1 metric columns into service-level indicators.

Why: Sock Shop / Train Ticket ship dozens of Prometheus series per container.
Classical causal discovery (especially Granger) is impractical at that width, and
the thesis research question is about *service* root-cause localization.
We keep only canonical per-service cpu / mem / latency series.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd

# Preferred raw suffixes mapped to a canonical family.
# First match in each list wins when several candidates exist for one service.
CPU_CANDIDATES: Sequence[str] = (
    "cpu",  # Online Boutique style
    "container-cpu-usage-seconds-total",
    "container-cpu-system-seconds-total",
    "container-cpu-user-seconds-total",
)

MEM_CANDIDATES: Sequence[str] = (
    "mem",  # Online Boutique style
    "container-memory-working-set-bytes",
    "container-memory-usage-bytes",
    "container-memory-rss",
)

LATENCY_CANDIDATES: Sequence[str] = (
    "latency",  # Online Boutique style (already latency-90 renamed in some pipelines)
    "latency-90",
    "istio-latency-90",
    "istio-latency-95",
    "istio-latency-99",
    "istio-latency-50",
)

FAMILY_CANDIDATES = {
    "cpu": CPU_CANDIDATES,
    "mem": MEM_CANDIDATES,
    "latency": LATENCY_CANDIDATES,
}

# Entities that are infrastructure / noise for service-level RCA.
DEFAULT_DROP_SERVICES: Set[str] = {
    "main",
    "redis",
    "PassthroughCluster",
    "frontend-external",
    "rabbitmq",
    "rabbitmq-exporter",
    "queue-master",
    "session-db",
}


def split_service_metric(column: str) -> Optional[Tuple[str, str]]:
    """
    Split ``service_metricSuffix`` on the first underscore.

    Why first underscore: service names use hyphens (``front-end``, ``ts-auth-service``),
    while metric suffixes start after the first ``_``.
    """
    if column in {"time", "Time", "time.1"} or "_" not in column:
        return None
    service, metric = column.split("_", 1)
    return service, metric


def should_drop_service(service: str, extra_drop: Optional[Set[str]] = None) -> bool:
    """
    Return True if this entity should be excluded from service-level graphs.

    Drops explicit infra names, DB sidecars (``*-db``, ``*-mongo``), and exporters.
    """
    drop = set(DEFAULT_DROP_SERVICES)
    if extra_drop:
        drop |= set(extra_drop)
    if service in drop:
        return True
    lower = service.lower()
    if lower.endswith("-db") or lower.endswith("-mongo") or lower.endswith("-exporter"):
        return True
    return False


def _pick_series(
    by_metric: Dict[str, str],
    candidates: Sequence[str],
) -> Optional[str]:
    """Return the original column name for the first matching candidate suffix."""
    for suffix in candidates:
        if suffix in by_metric:
            return by_metric[suffix]
    return None


def to_service_level(
    df: pd.DataFrame,
    families: Sequence[str] = ("cpu", "mem", "latency"),
    drop_services: Optional[Set[str]] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Build a service-level metric table from a raw RE1 metrics DataFrame.

    Output columns look like ``carts_cpu``, ``carts_mem``, ``carts_latency``,
    plus ``time`` if present. Missing families for a service are simply omitted.

    Args:
        df: Raw metrics including a ``time`` column when available.
        families: Which indicator families to keep.
        drop_services: Extra service names to drop on top of defaults.
        verbose: Print before/after column counts for sanity checks.
    """
    out: Dict[str, pd.Series] = {}
    if "time" in df.columns:
        out["time"] = df["time"]

    # service -> {raw_suffix -> column_name}
    grouped: Dict[str, Dict[str, str]] = {}
    skipped_infra = 0
    for col in df.columns:
        parsed = split_service_metric(col)
        if parsed is None:
            continue
        service, metric = parsed
        if should_drop_service(service, drop_services):
            skipped_infra += 1
            continue
        grouped.setdefault(service, {})[metric] = col

    selected = 0
    for service, by_metric in sorted(grouped.items()):
        for family in families:
            if family not in FAMILY_CANDIDATES:
                raise ValueError(f"Unknown family: {family}")
            src_col = _pick_series(by_metric, FAMILY_CANDIDATES[family])
            if src_col is None:
                continue
            new_name = f"{service}_{family}"
            out[new_name] = df[src_col]
            selected += 1

    result = pd.DataFrame(out)
    if verbose:
        raw = len([c for c in df.columns if c not in {"time", "Time", "time.1"}])
        kept = len([c for c in result.columns if c != "time"])
        n_services = len({c.split("_", 1)[0] for c in result.columns if c != "time"})
        print(
            f"[service_level] raw_metrics={raw} -> service_level={kept} "
            f"(services~{n_services}, skipped_infra_cols={skipped_infra})"
        )
    return result


def service_name_from_column(column: str) -> str:
    """Extract the service entity from a ``service_family`` column name."""
    parsed = split_service_metric(column)
    if parsed is None:
        return column
    return parsed[0]


def collapse_ranks_to_services(ranked_columns: Iterable[str]) -> List[str]:
    """
    Convert a ranking over metric columns into a ranking over services.

    Why: PageRank scores individual series (e.g. ``carts_cpu``); service-level
    top-k accuracy needs unique services in first-seen order.
    """
    services: List[str] = []
    seen: Set[str] = set()
    for col in ranked_columns:
        svc = service_name_from_column(col)
        if svc not in seen:
            seen.add(svc)
            services.append(svc)
    return services
