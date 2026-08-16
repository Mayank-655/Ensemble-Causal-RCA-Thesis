"""LiNGAM wrapper (DirectLiNGAM via causal-learn)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from causallearn.search.FCMBased.lingam import DirectLiNGAM

from src.preprocessing.service_level import collapse_ranks_to_services

from .base import AlgorithmResult, metric_matrix, pagerank_ranks


def run_lingam(data: pd.DataFrame) -> AlgorithmResult:
    """
    Fit DirectLiNGAM, binarize the adjacency, and rank nodes by PageRank.

    DirectLiNGAM is preferred over ICALiNGAM here for speed/stability on modest
    service-level graphs (thesis first pass).
    """
    t0 = time.perf_counter()
    mat, names = metric_matrix(data)
    notes = ""
    try:
        model = DirectLiNGAM()
        model.fit(mat)
        adj = np.asarray(model.adjacency_matrix_)
        adj = (np.abs(adj) > 0).astype(int)
        ranked_metrics = pagerank_ranks(adj, names)
    except Exception as exc:
        adj = np.zeros((len(names), len(names)), dtype=int)
        ranked_metrics = list(names)
        notes = f"LiNGAM failed: {exc}"
    runtime = time.perf_counter() - t0
    return AlgorithmResult(
        name="lingam",
        ranked_metrics=ranked_metrics,
        ranked_services=collapse_ranks_to_services(ranked_metrics),
        adjacency=adj,
        runtime_seconds=runtime,
        n_nodes=len(names),
        notes=notes,
    )
