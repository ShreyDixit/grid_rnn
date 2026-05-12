"""Stability and collapse diagnostics."""

from __future__ import annotations

import torch

from grid_reservoir.diagnostics.dimensionality import effective_rank
from grid_reservoir.training.evaluation import state_summary


def stability_report(states: torch.Tensor, washout: int = 0, explode_threshold: float = 100.0) -> dict[str, float | bool]:
    """Summarize boundedness, variance, and effective rank."""

    summary = state_summary(states, washout=washout)
    summary["effective_rank"] = effective_rank(states, washout=washout)
    summary["exploded"] = bool(summary["state_abs_max"] > explode_threshold)
    summary["vanished"] = bool(summary["state_std"] < 1e-6)
    return summary
