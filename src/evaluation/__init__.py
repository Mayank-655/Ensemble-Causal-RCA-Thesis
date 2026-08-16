"""Evaluation: top-k accuracy, comparison tables, runtime, significance."""

from .topk import ScoreBoard, average_at_k, hit_at_k

__all__ = ["ScoreBoard", "hit_at_k", "average_at_k"]
