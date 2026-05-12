"""Feature preprocessing for reservoir readouts."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from grid_rnn.utils.math import ensure_batched_sequence


def sequence_window(x: torch.Tensor, start: int = 0, end: int | None = None) -> torch.Tensor:
    """Return a [B, T_window, D] slice from sequence data."""

    x_batched, _ = ensure_batched_sequence(x)
    stop = x_batched.shape[1] if end is None else end
    if start < 0 or stop <= start or stop > x_batched.shape[1]:
        msg = f"invalid window start={start}, end={end}, T={x_batched.shape[1]}"
        raise ValueError(msg)
    return x_batched[:, start:stop, :]


def flatten_window(x: torch.Tensor, start: int = 0, end: int | None = None) -> torch.Tensor:
    """Flatten a sequence window to [B*T_window, D]."""

    window = sequence_window(x, start=start, end=end)
    return window.reshape(-1, window.shape[-1])


@dataclass(frozen=True)
class FeatureStandardizer:
    """Train-set-only standardization for reservoir state blocks."""

    mean: torch.Tensor
    std: torch.Tensor

    @classmethod
    def fit(cls, states: torch.Tensor, start: int = 0, end: int | None = None) -> "FeatureStandardizer":
        """Fit statistics from a training window only."""

        flat = flatten_window(states.detach(), start=start, end=end).to(torch.float64)
        mean = flat.mean(dim=0, keepdim=True)
        std = flat.std(dim=0, keepdim=True).clamp_min(1e-8)
        return cls(mean=mean.to(states.dtype), std=std.to(states.dtype))

    def transform(self, states: torch.Tensor) -> torch.Tensor:
        """Apply train-set statistics to any sequence split."""

        x, unbatched = ensure_batched_sequence(states.detach())
        mean = self.mean.to(device=x.device, dtype=x.dtype)
        std = self.std.to(device=x.device, dtype=x.dtype)
        out = (x - mean) / std
        return out.squeeze(0) if unbatched else out


def concatenate_standardized_blocks(
    blocks: list[torch.Tensor],
    standardizers: list[FeatureStandardizer],
    scales: list[float] | None = None,
) -> torch.Tensor:
    """Transform blocks independently and concatenate them along feature dim."""

    if len(blocks) != len(standardizers):
        raise ValueError("blocks and standardizers must have the same length")
    if scales is None:
        scales = [1.0 for _ in blocks]
    if len(scales) != len(blocks):
        raise ValueError("scales and blocks must have the same length")
    parts = [scale * standardizer.transform(block) for block, standardizer, scale in zip(blocks, standardizers, scales)]
    return torch.cat(parts, dim=-1)
