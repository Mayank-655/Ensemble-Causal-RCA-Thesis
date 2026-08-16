"""Granger-causality graph wrapper (pairwise statsmodels tests)."""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests

from src.preprocessing.service_level import collapse_ranks_to_services

from .base import AlgorithmResult, metric_matrix, pagerank_ranks


def _granger_adjacency(
    data: pd.DataFrame,
    maxlag: int = 2,
    p_threshold: float = 0.05,
) -> np.ndarray:
    """
    Build a directed adjacency where edge j -> i exists if j Granger-causes i.

    Pairwise tests are expensive in the number of metrics; service-level columns
    keep this tractable for the thesis experiments.
    """
    names = list(data.columns)
    n = len(names)
    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    out = grangercausalitytests(
                        data[[names[i], names[j]]],
                        maxlag=maxlag,
                        verbose=False,
                    )
                except Exception:
                    continue
            caused = False
            for _, test_res in out.items():
                # Average p-values across available tests at this lag.
                pvals = [v[1] for _, v in test_res[0].items()]
                if pvals and (sum(pvals) / len(pvals)) < p_threshold:
                    caused = True
                    break
            if caused:
                adj[i, j] = 1
    return adj


def run_granger(
    data: pd.DataFrame,
    maxlag: int = 2,
    p_threshold: float = 0.05,
) -> AlgorithmResult:
    """Run pairwise Granger tests, then PageRank for a root-cause ranking."""
    t0 = time.perf_counter()
    # Work without the time column.
    metric_df = data.drop(columns=["time"], errors="ignore")
    mat, names = metric_matrix(data)
    notes = ""
    try:
        adj = _granger_adjacency(metric_df, maxlag=maxlag, p_threshold=p_threshold)
        ranked_metrics = pagerank_ranks(adj, names)
    except Exception as exc:
        adj = np.zeros((len(names), len(names)), dtype=int)
        ranked_metrics = list(names)
        notes = f"Granger failed: {exc}"
    runtime = time.perf_counter() - t0
    return AlgorithmResult(
        name="granger",
        ranked_metrics=ranked_metrics,
        ranked_services=collapse_ranks_to_services(ranked_metrics),
        adjacency=adj,
        runtime_seconds=runtime,
        n_nodes=len(names),
        notes=notes,
    )
