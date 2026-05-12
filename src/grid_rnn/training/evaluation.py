"""Evaluation metrics for reservoir experiments."""

from __future__ import annotations

from typing import Any

import torch

from grid_rnn.utils.math import flatten_time_batch


def mse(y_true: torch.Tensor, y_pred: torch.Tensor, washout: int = 0) -> float:
    """Mean squared error after optional washout."""

    yt = flatten_time_batch(y_true, washout=washout)
    yp = flatten_time_batch(y_pred, washout=washout)
    return float(torch.mean((yt - yp) ** 2).item())


def nrmse(y_true: torch.Tensor, y_pred: torch.Tensor, washout: int = 0) -> float:
    """Normalized RMSE using the target standard deviation."""

    yt = flatten_time_batch(y_true, washout=washout)
    yp = flatten_time_batch(y_pred, washout=washout)
    rmse = torch.sqrt(torch.mean((yt - yp) ** 2))
    denom = torch.std(yt).clamp_min(1e-8)
    return float((rmse / denom).item())


def memory_capacity_score(y_true: torch.Tensor, y_pred: torch.Tensor, washout: int = 0) -> float:
    """Squared correlation score for delayed-memory style tasks."""

    yt = flatten_time_batch(y_true, washout=washout)
    yp = flatten_time_batch(y_pred, washout=washout)
    yt = yt - yt.mean(dim=0, keepdim=True)
    yp = yp - yp.mean(dim=0, keepdim=True)
    numerator = torch.sum(yt * yp, dim=0)
    denominator = torch.sqrt(torch.sum(yt**2, dim=0) * torch.sum(yp**2, dim=0)).clamp_min(1e-8)
    return float(torch.mean((numerator / denominator) ** 2).item())


def evaluate_predictions(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    washout: int = 0,
    include_memory_capacity: bool = False,
) -> dict[str, Any]:
    """Return common scalar metrics for a prediction tensor."""

    out: dict[str, Any] = {
        "mse": mse(y_true, y_pred, washout=washout),
        "nrmse": nrmse(y_true, y_pred, washout=washout),
    }
    if include_memory_capacity:
        out["memory_capacity"] = memory_capacity_score(y_true, y_pred, washout=washout)
    return out


def state_stability_summary(states: torch.Tensor, washout: int = 0) -> dict[str, float]:
    """Summarize reservoir state magnitudes after washout."""

    flat = flatten_time_batch(states.detach(), washout=washout)
    return {
        "state_abs_mean": float(flat.abs().mean().item()),
        "state_abs_max": float(flat.abs().max().item()),
        "state_std": float(flat.std().item()),
    }
