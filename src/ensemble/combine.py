"""
Combine ranked service lists from multiple baselines into one ranking.

Supports (1) Borda / rank averaging and (2) weighted reciprocal-rank scoring.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence


ALGORITHMS = ("pc", "lingam", "granger")


def borda_combine(ranked_by_algo: Mapping[str, Sequence[str]]) -> List[str]:
    """
    Borda-style rank averaging (ablation baseline).

    Each algorithm awards ``L - rank`` points to a service (``L`` = list length).
    Services are sorted by total points descending. No learned weights.
    """
    scores: Dict[str, float] = {}
    for algo in ALGORITHMS:
        ranking = list(ranked_by_algo[algo])
        L = len(ranking)
        for rank, svc in enumerate(ranking):
            scores[svc] = scores.get(svc, 0.0) + float(L - rank)
    return [s for s, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def weighted_reciprocal_rank_combine(
    ranked_by_algo: Mapping[str, Sequence[str]],
    weights: Mapping[str, float],
) -> List[str]:
    """
    Weighted ensemble: ``score(s) = sum_i w_i / (rank_i(s) + 1)``.

    Why reciprocal rank: higher placements contribute more, and the score is a
    smooth function of the discrete ranking — useful when searching weights.
    Missing services in a list get rank = len(list) (worst+1 penalty).
    """
    scores: Dict[str, float] = {}
    all_services = set()
    for algo in ALGORITHMS:
        all_services.update(ranked_by_algo[algo])

    for algo in ALGORITHMS:
        ranking = list(ranked_by_algo[algo])
        rank_of = {svc: i for i, svc in enumerate(ranking)}
        w = float(weights[algo])
        fallback = len(ranking)
        for svc in all_services:
            r = rank_of.get(svc, fallback)
            scores[svc] = scores.get(svc, 0.0) + w / (r + 1.0)

    return [s for s, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
