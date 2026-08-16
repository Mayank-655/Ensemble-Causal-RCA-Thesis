"""
Configurable preprocessing parameters for the RE1 pipeline.

Defaults follow RCAEval's evaluation harness (main.py) where documented.
Nothing here should be treated as a silent hardcode inside algorithms —
callers pass an explicit PreprocessConfig (or override fields).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional


@dataclass
class PreprocessConfig:
    """
    Parameters that materially affect causal-discovery inputs.

    Attributes:
        data_root: Root directory containing RE1 system folders.
        window_minutes: RCAEval ``--length`` value (CLI name: minutes).
            Default 20 matches main.py. How this maps to rows depends on
            ``row_count_mode``.
        row_count_mode:
            - ``rca_eval_harness``: ``rows = window_minutes * 60 // 2``
              (exact main.py formula; first-pass default).
            - ``wall_clock``: ``rows ≈ window_minutes * 60 / native_seconds_per_point``
              using the observed/configured native step.
        native_seconds_per_point: Observed RE1 metric step (~1.0s in Phase 1).
            Used for wall-clock mode and for sanity-check prints only.
        resample_rule: Pandas offset alias for resampling (e.g. '5s').
            None means keep RE1 native granularity (first-pass default).
        fill_method: How to handle missing values after alignment
            ('ffill_zero' mirrors RCAEval: forward-fill then fillna(0)).
        drop_latency_50: If True, drop columns ending with '_latency-50'
            (RCAEval keeps latency-90 / renames to _latency).
        normalize: If True, z-score each metric column (excluding time).
        metric_level: ``service`` keeps canonical cpu/mem/latency per service
            (locked thesis default). ``raw`` keeps almost all columns (debug only).
    """

    data_root: Path = field(default_factory=lambda: Path("data") / "RE1")
    window_minutes: int = 20
    row_count_mode: Literal["rca_eval_harness", "wall_clock"] = "rca_eval_harness"
    native_seconds_per_point: float = 1.0
    resample_rule: Optional[str] = None
    fill_method: str = "ffill_zero"
    drop_latency_50: bool = True
    normalize: bool = False
    metric_level: Literal["service", "raw"] = "service"

    def expected_points_per_side(self) -> int:
        """
        Number of metric rows kept on one side of inject_time.

        Why two modes: RCAEval's harness converts ``--length`` with ``* 60 // 2``
        (historically assuming ~2s samples). Phase 1 showed ~1s native steps,
        so that formula yields ~10 min wall-clock. We default to matching the
        harness row counts for comparability, and expose wall-clock mode for
        an explicit later sweep.
        """
        if self.row_count_mode == "rca_eval_harness":
            return int(self.window_minutes * 60 // 2)
        if self.row_count_mode == "wall_clock":
            return int(self.window_minutes * 60 / self.native_seconds_per_point)
        raise ValueError(f"Unknown row_count_mode: {self.row_count_mode}")

    def approximate_wall_clock_minutes(self) -> float:
        """Approximate wall-clock minutes implied by ``expected_points_per_side``."""
        return (
            self.expected_points_per_side()
            * self.native_seconds_per_point
            / 60.0
        )
