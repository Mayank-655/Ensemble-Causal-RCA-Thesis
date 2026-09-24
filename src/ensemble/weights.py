"""
Weight models for the ensemble.

Approach B: one conditional softmax model with fault type as input, trained
jointly on all validation cases (not five independent per-fault searches).
Also: a single fixed-weight softmax (no fault conditioning).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.optimize import differential_evolution
from scipy.special import softmax

from src.ensemble.combine import ALGORITHMS, weighted_reciprocal_rank_combine
from src.evaluation.topk import average_at_k, hit_at_k

FAULT_TYPES = ("cpu", "delay", "disk", "loss", "mem", "socket")


@dataclass
class CaseBundle:
    """One validation case with all three baseline rankings."""

    case_id: str
    root_service: str
    root_fault: str
    system: str
    ranked_by_algo: Dict[str, List[str]]


def _weights_from_logits2(x: np.ndarray) -> Dict[str, float]:
    """Map 2 free logits to a 3-way softmax (last logit fixed at 0)."""
    logits = np.array([x[0], x[1], 0.0], dtype=float)
    w = softmax(logits)
    return {a: float(w[i]) for i, a in enumerate(ALGORITHMS)}


def _eval_avg5(
    cases: Sequence[CaseBundle],
    weight_fn,
) -> float:
    """Mean Avg@5 over cases given a callable case -> weight dict."""
    if not cases:
        return 0.0
    total = 0.0
    for case in cases:
        w = weight_fn(case)
        ranking = weighted_reciprocal_rank_combine(case.ranked_by_algo, w)
        total += average_at_k(ranking, case.root_service, 5)
    return total / len(cases)


def evaluate_weights_on_cases(
    cases: Sequence[CaseBundle],
    weight_fn,
) -> Dict[str, float]:
    """Return AC@1/3/5 and Avg@5 for an ensemble weight function."""
    n = len(cases)
    if n == 0:
        return {"n": 0, "ac@1": 0.0, "ac@3": 0.0, "ac@5": 0.0, "avg@5": 0.0}
    hits = {1: 0, 3: 0, 5: 0}
    avg5 = 0.0
    for case in cases:
        ranking = weighted_reciprocal_rank_combine(case.ranked_by_algo, weight_fn(case))
        for k in (1, 3, 5):
            hits[k] += hit_at_k(ranking, case.root_service, k)
        avg5 += average_at_k(ranking, case.root_service, 5)
    return {
        "n": float(n),
        "ac@1": hits[1] / n,
        "ac@3": hits[3] / n,
        "ac@5": hits[5] / n,
        "avg@5": avg5 / n,
    }


@dataclass
class FixedWeightModel:
    """Single softmax weight vector shared by all cases (no fault input)."""

    weights: Dict[str, float]

    def weight_fn(self, case: CaseBundle) -> Dict[str, float]:
        return self.weights

    @classmethod
    def fit(cls, train_cases: Sequence[CaseBundle], seed: int = 42) -> "FixedWeightModel":
        """
        Search 2 free logits to maximize Avg@5 on ``train_cases``.

        Joint over all fault types — one weight triple for every case.
        """

        def objective(x: np.ndarray) -> float:
            w = _weights_from_logits2(x)
            return -_eval_avg5(train_cases, lambda _c: w)

        result = differential_evolution(
            objective,
            bounds=[(-4.0, 4.0), (-4.0, 4.0)],
            seed=seed,
            polish=True,
            workers=1,
            updating="immediate",
        )
        return cls(weights=_weights_from_logits2(result.x))


@dataclass
class ConditionalWeightModel:
    """
    Approach B: fault type → softmax weights via a single parameter table.

    Internally stores logits of shape (n_faults, 2) free params per fault
    (third logit fixed at 0). All parameters are optimized **jointly** to
    maximize Avg@5 on the full training set — one objective, not five separate
    per-fault searches.
    """

    # fault -> {algo: weight}
    weights_by_fault: Dict[str, Dict[str, float]]

    def weight_fn(self, case: CaseBundle) -> Dict[str, float]:
        fault = case.root_fault
        if fault not in self.weights_by_fault:
            # Unseen fault: uniform fallback
            return {a: 1.0 / len(ALGORITHMS) for a in ALGORITHMS}
        return self.weights_by_fault[fault]

    @classmethod
    def fit(cls, train_cases: Sequence[CaseBundle], seed: int = 42) -> "ConditionalWeightModel":
        faults = list(FAULT_TYPES)
        # 2 free logits per fault → length 12 vector (6 fault types)
        n_free = len(faults) * 2

        def unpack(x: np.ndarray) -> Dict[str, Dict[str, float]]:
            out: Dict[str, Dict[str, float]] = {}
            for i, f in enumerate(faults):
                out[f] = _weights_from_logits2(x[2 * i : 2 * i + 2])
            return out

        def objective(x: np.ndarray) -> float:
            table = unpack(x)

            def wf(case: CaseBundle) -> Dict[str, float]:
                return table.get(case.root_fault, {a: 1.0 / 3 for a in ALGORITHMS})

            return -_eval_avg5(train_cases, wf)

        result = differential_evolution(
            objective,
            bounds=[(-4.0, 4.0)] * n_free,
            seed=seed,
            polish=True,
            workers=1,
            updating="immediate",
            # Slightly more budget: 12-D joint search (6 fault types)
            maxiter=50,
            popsize=12,
        )
        return cls(weights_by_fault=unpack(result.x))
