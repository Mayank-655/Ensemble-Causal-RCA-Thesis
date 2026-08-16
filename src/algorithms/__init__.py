"""Baseline algorithm registry."""

from .granger import run_granger
from .lingam import run_lingam
from .pc import run_pc

ALGORITHMS = {
    "pc": run_pc,
    "lingam": run_lingam,
    "granger": run_granger,
}

__all__ = ["ALGORITHMS", "run_pc", "run_lingam", "run_granger"]
