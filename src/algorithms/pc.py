"""PC algorithm wrapper (constraint-based causal discovery via causal-learn)."""

from __future__ import annotations

import time
from typing import List

import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.PC import pc

from src.preprocessing.service_level import collapse_ranks_to_services

from .base import AlgorithmResult, metric_matrix, pagerank_ranks


def _pc_adjacency(data: np.ndarray, node_names: List[str], alpha: float = 0.05) -> np.ndarray:
    """
    Run PC and convert causal-learn's graph encoding into a 0/1 adjacency.

    causal-learn uses: -1 / 1 for directed edges and -1 / -1 for undirected.
    We keep an edge whenever any association is present so PageRank can run.
    """
    cg = pc(
        data,
        alpha=alpha,
        indep_test="fisherz",
        stable=True,
        show_progress=False,
        node_names=node_names,
    )
    g = np.asarray(cg.G.graph)
    n = g.shape[0]
    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            if g[i, j] != 0:
                adj[i, j] = 1
    return adj


def run_pc(data: pd.DataFrame, alpha: float = 0.05) -> AlgorithmResult:
    """
    Discover a PC graph on service-level metrics and rank nodes by PageRank.

    Why PageRank after PC: PC alone returns a graph, not a root-cause list.
    Ranking nodes by centrality is the standard RCAEval-style conversion.
    """
    t0 = time.perf_counter()
    mat, names = metric_matrix(data)
    notes = ""
    try:
        adj = _pc_adjacency(mat, names, alpha=alpha)
        ranked_metrics = pagerank_ranks(adj, names)
    except Exception as exc:  # academic pipeline: record failure, don't crash the sweep
        adj = np.zeros((len(names), len(names)), dtype=int)
        ranked_metrics = list(names)
        notes = f"PC failed: {exc}"
    runtime = time.perf_counter() - t0
    return AlgorithmResult(
        name="pc",
        ranked_metrics=ranked_metrics,
        ranked_services=collapse_ranks_to_services(ranked_metrics),
        adjacency=adj,
        runtime_seconds=runtime,
        n_nodes=len(names),
        notes=notes,
    )
