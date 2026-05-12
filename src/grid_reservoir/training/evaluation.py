"""Evaluation metrics for reservoir experiments."""

from __future__ import annotations

from typing import Any

import torch

from grid_reservoir.utils.math import angular_error, flatten_time_batch


def mse(y_true: torch.Tensor, y_pred: torch.Tensor, washout: int = 0) -> float:
    yt = flatten_time_batch(y_true, washout=washout)
    yp = flatten_time_batch(y_pred, washout=washout)
    return float(torch.mean((yt - yp) ** 2).item())


def nrmse(y_true: torch.Tensor, y_pred: torch.Tensor, washout: int = 0) -> float:
    yt = flatten_time_batch(y_true, washout=washout)
    yp = flatten_time_batch(y_pred, washout=washout)
    rmse = torch.sqrt(torch.mean((yt - yp) ** 2))
    return float((rmse / torch.std(yt).clamp_min(1e-8)).item())


def memory_capacity_score(y_true: torch.Tensor, y_pred: torch.Tensor, washout: int = 0) -> float:
    yt = flatten_time_batch(y_true, washout=washout)
    yp = flatten_time_batch(y_pred, washout=washout)
    yt = yt - yt.mean(dim=0, keepdim=True)
    yp = yp - yp.mean(dim=0, keepdim=True)
    corr = torch.sum(yt * yp, dim=0) / torch.sqrt(torch.sum(yt**2, dim=0) * torch.sum(yp**2, dim=0)).clamp_min(1e-8)
    return float(torch.mean(corr**2).item())


def circular_angle_rmse(prediction: torch.Tensor, target_positions: torch.Tensor, washout: int = 0) -> float:
    pred = flatten_time_batch(prediction, washout=washout)
    pos = flatten_time_batch(target_positions, washout=washout)
    pairs = pred.reshape(pred.shape[0], pos.shape[-1], 2)
    pred_angle = torch.atan2(pairs[..., 1], pairs[..., 0])
    return float(torch.sqrt(torch.mean(angular_error(pred_angle, pos) ** 2)).item())


def state_summary(states: torch.Tensor, washout: int = 0) -> dict[str, float]:
    flat = flatten_time_batch(states.detach(), washout=washout)
    return {
        "state_mean": float(flat.mean().item()),
        "state_std": float(flat.std().item()),
        "state_abs_max": float(flat.abs().max().item()),
    }


def evaluate_predictions(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    washout: int = 0,
    include_memory_capacity: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {"mse": mse(y_true, y_pred, washout), "nrmse": nrmse(y_true, y_pred, washout)}
    if include_memory_capacity:
        out["memory_capacity"] = memory_capacity_score(y_true, y_pred, washout)
    return out
