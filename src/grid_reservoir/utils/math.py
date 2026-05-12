"""Shape and numerical helpers for sequence reservoirs."""

from __future__ import annotations

import math

import torch

TWO_PI = 2.0 * math.pi


def ensure_batched_sequence(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Return x as [batch, time, dim] and whether it was originally unbatched."""

    if x.ndim == 2:
        return x.unsqueeze(0), True
    if x.ndim == 3:
        return x, False
    raise ValueError(f"expected [T, D] or [B, T, D], got {tuple(x.shape)}")


def sequence_window(x: torch.Tensor, start: int = 0, end: int | None = None) -> torch.Tensor:
    """Slice sequence data as [B, T_window, D]."""

    x_batched, _ = ensure_batched_sequence(x)
    stop = x_batched.shape[1] if end is None else end
    if start < 0 or stop <= start or stop > x_batched.shape[1]:
        raise ValueError(f"invalid sequence window start={start}, end={end}, T={x_batched.shape[1]}")
    return x_batched[:, start:stop, :]


def flatten_time_batch(x: torch.Tensor, washout: int = 0) -> torch.Tensor:
    """Flatten [B, T, D] or [T, D] sequence data after washout."""

    window = sequence_window(x, start=washout, end=None)
    return window.reshape(-1, window.shape[-1])


def flatten_window(x: torch.Tensor, start: int = 0, end: int | None = None) -> torch.Tensor:
    """Flatten a sequence window to [B*T_window, D]."""

    window = sequence_window(x, start=start, end=end)
    return window.reshape(-1, window.shape[-1])


def angular_error(pred_angle: torch.Tensor, target_angle: torch.Tensor) -> torch.Tensor:
    """Return wrapped angular difference in [-pi, pi]."""

    return torch.atan2(torch.sin(pred_angle - target_angle), torch.cos(pred_angle - target_angle))
