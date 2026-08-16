"""
Top-k accuracy metrics for root-cause rankings.

Follows RCAEval's AC@k / Avg@k idea at *service* granularity (coarse-grained).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence


def hit_at_k(ranked_services: Sequence[str], root_service: str, k: int) -> int:
    """Return 1 if the true root service appears in the top-k ranks, else 0."""
    return int(root_service in list(ranked_services)[:k])


def average_at_k(ranked_services: Sequence[str], root_service: str, k: int) -> float:
    """
    Avg@k = mean of hit@1..hit@k for a single case.

    This matches RCAEval's per-evaluator ``average_service(k)`` definition when
    aggregated across cases.
    """
    if k <= 0:
        return 0.0
    return sum(hit_at_k(ranked_services, root_service, j) for j in range(1, k + 1)) / k


@dataclass
class ScoreBoard:
    """Accumulates top-k hits across many cases for one algorithm."""

    name: str
    ks: Sequence[int] = (1, 3, 5)
    hits: Dict[int, int] = field(default_factory=dict)
    avg5_sum: float = 0.0
    n: int = 0
    runtimes: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.hits = {k: 0 for k in self.ks}

    def add(self, ranked_services: Sequence[str], root_service: str, runtime: float) -> None:
        """Record one case outcome."""
        self.n += 1
        self.runtimes.append(runtime)
        for k in self.ks:
            self.hits[k] += hit_at_k(ranked_services, root_service, k)
        self.avg5_sum += average_at_k(ranked_services, root_service, 5)

    def summary(self) -> Dict[str, float]:
        """Return AC@k, Avg@5, and mean runtime."""
        if self.n == 0:
            return {"n": 0}
        out = {"n": float(self.n), "avg@5": self.avg5_sum / self.n}
        for k in self.ks:
            out[f"ac@{k}"] = self.hits[k] / self.n
        out["mean_runtime_s"] = sum(self.runtimes) / len(self.runtimes)
        return out
