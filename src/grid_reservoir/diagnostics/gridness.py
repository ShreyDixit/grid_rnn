"""Simple periodicity diagnostics for grid-like module features."""

from __future__ import annotations

import torch

from grid_reservoir.utils.math import flatten_time_batch


def feature_position_correlation(features: torch.Tensor, positions: torch.Tensor, washout: int = 0) -> float:
    """Mean absolute correlation between features and circular position codes.

    This is not a biological gridness score. It is a cheap sanity check that
    some module activity is systematically related to periodic position.
    """

    x = flatten_time_batch(features.detach(), washout=washout).to(torch.float64)
    pos = flatten_time_batch(positions.detach(), washout=washout).to(torch.float64)
    circular = torch.cat([torch.cos(pos), torch.sin(pos)], dim=-1)
    x = x - x.mean(dim=0, keepdim=True)
    circular = circular - circular.mean(dim=0, keepdim=True)
    cov = x.T @ circular
    denom = torch.sqrt(torch.sum(x**2, dim=0, keepdim=True).T @ torch.sum(circular**2, dim=0, keepdim=True)).clamp_min(1e-8)
    corr = cov / denom
    return float(corr.abs().mean().item())
