"""Path integration tasks on periodic domains."""

from __future__ import annotations

import math

import torch

from grid_rnn.data.synthetic import SequenceDataset


def generate_path_integration(
    length: int,
    batch_size: int = 1,
    dim: int = 2,
    seed: int = 0,
    velocity_scale: float = 0.18,
    boundary: float = 2.0 * math.pi,
    random_initial_position: bool = False,
) -> SequenceDataset:
    """Generate velocity-to-position integration with periodic boundaries.

    Inputs are velocities. Targets are sin/cos encodings of the wrapped
    position, which keeps the regression target continuous across the boundary.
    """

    if dim <= 0:
        raise ValueError("dim must be positive")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    velocities = velocity_scale * torch.randn(batch_size, length, dim, generator=gen)
    if random_initial_position:
        initial = boundary * torch.rand(batch_size, 1, dim, generator=gen)
    else:
        initial = torch.zeros(batch_size, 1, dim)
    positions = torch.remainder(initial + torch.cumsum(velocities, dim=1), boundary)
    targets = torch.cat([torch.cos(positions), torch.sin(positions)], dim=-1)
    return SequenceDataset(
        inputs=velocities.float(),
        targets=targets.float(),
        name=f"path_integration_{dim}d",
        metadata={
            "dim": dim,
            "boundary": boundary,
            "random_initial_position": random_initial_position,
            "positions": positions.float(),
        },
    )
