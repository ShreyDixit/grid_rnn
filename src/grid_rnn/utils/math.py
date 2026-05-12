"""Mathematical helpers for toroidal reservoir dynamics."""

from __future__ import annotations

import math

import torch

TWO_PI = 2.0 * math.pi


def wrap_to_2pi(x: torch.Tensor) -> torch.Tensor:
    """Wrap angles to the interval [0, 2*pi)."""

    return torch.remainder(x, TWO_PI)


def wrap_to_pi(x: torch.Tensor) -> torch.Tensor:
    """Wrap angular differences to [-pi, pi]."""

    return torch.atan2(torch.sin(x), torch.cos(x))


def circular_lerp(
    start: torch.Tensor, end: torch.Tensor, weight: float | torch.Tensor
) -> torch.Tensor:
    """Interpolate angles on the circle using their unit-complex embedding.

    Directly mixing angle values is wrong near the branch cut. This function
    interpolates cos/sin coordinates and converts back to an angle.
    """

    w = torch.as_tensor(weight, dtype=start.dtype, device=start.device)
    real = (1.0 - w) * torch.cos(start) + w * torch.cos(end)
    imag = (1.0 - w) * torch.sin(start) + w * torch.sin(end)
    return wrap_to_2pi(torch.atan2(imag, real))


def ensure_batched_sequence(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Return x as [batch, time, dim] and whether it was originally unbatched."""

    if x.ndim == 2:
        return x.unsqueeze(0), True
    if x.ndim == 3:
        return x, False
    msg = f"expected [T, D] or [B, T, D], got shape {tuple(x.shape)}"
    raise ValueError(msg)


def flatten_time_batch(x: torch.Tensor, washout: int = 0) -> torch.Tensor:
    """Flatten [B, T, D] or [T, D] sequence data after a washout prefix."""

    x_batched, _ = ensure_batched_sequence(x)
    if washout < 0 or washout >= x_batched.shape[1]:
        msg = f"washout must be in [0, T), got washout={washout}, T={x_batched.shape[1]}"
        raise ValueError(msg)
    return x_batched[:, washout:, :].reshape(-1, x_batched.shape[-1])
