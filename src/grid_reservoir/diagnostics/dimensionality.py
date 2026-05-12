"""Reservoir dimensionality diagnostics."""

from __future__ import annotations

import torch

from grid_reservoir.utils.math import flatten_time_batch


def effective_rank(states: torch.Tensor, washout: int = 0) -> float:
    """Entropy effective rank of centered reservoir states."""

    flat = flatten_time_batch(states.detach(), washout=washout).to(torch.float64)
    flat = flat - flat.mean(dim=0, keepdim=True)
    singular = torch.linalg.svdvals(flat)
    probs = singular / singular.sum().clamp_min(1e-12)
    entropy = -torch.sum(probs * torch.log(probs.clamp_min(1e-12)))
    return float(torch.exp(entropy).item())
