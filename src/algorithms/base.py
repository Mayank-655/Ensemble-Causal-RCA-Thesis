"""
Shared helpers for turning a causal adjacency matrix into a root-cause ranking.

RCAEval's metric-based causal baselines typically: discover a graph, then score
nodes (PageRank) and sort. We follow that pattern so rankings are comparable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import networkx as nx
import numpy as np
import pandas as pd


@dataclass
class AlgorithmResult:
    """Output of one baseline algorithm on one case."""

    name: str
    ranked_metrics: List[str]
    ranked_services: List[str]
    adjacency: Optional[np.ndarray]
    runtime_seconds: float
    n_nodes: int
    notes: str = ""


def metric_matrix(data: pd.DataFrame) -> tuple[np.ndarray, List[str]]:
    """Drop ``time`` and return (ndarray, column_names) for causal discovery."""
    cols = [c for c in data.columns if c != "time"]
    if not cols:
        raise ValueError("No metric columns available after preprocessing")
    mat = data[cols].to_numpy(dtype=float)
    if np.isnan(mat).any():
        # Last-resort guard; pipeline should already have filled NaNs.
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    return mat, cols


def pagerank_ranks(adjacency: np.ndarray, node_names: Sequence[str]) -> List[str]:
    """
    Rank nodes by PageRank on the causal graph.

    If the graph has no edges, fall back to the original column order so the
    caller still receives a complete ranking (same spirit as RCAEval fallbacks).
    """
    n = len(node_names)
    if adjacency is None or adjacency.size == 0 or int(np.asarray(adjacency).sum()) == 0:
        return list(node_names)

    adj = np.asarray(adjacency, dtype=float)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(n):
            if adj[i, j] != 0:
                # Treat i <- j or i -> j consistently as an edge into i's score mass.
                G.add_edge(j, i)

    scores = nx.pagerank(G, alpha=0.85)
    ranked_idx = sorted(scores.keys(), key=lambda i: scores[i], reverse=True)
    return [node_names[i] for i in ranked_idx]
