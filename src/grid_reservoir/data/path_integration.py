"""Path integration tasks with optional periodic circular targets."""

from __future__ import annotations

import math

import torch

from grid_reservoir.data.synthetic import SequenceDataset


def generate_path_integration(
    length: int,
    batch_size: int = 1,
    dim: int = 2,
    seed: int = 0,
    velocity_scale: float = 0.18,
    boundary: float = 2.0 * math.pi,
    target_mode: str = "circular",
    random_initial_position: bool = False,
) -> SequenceDataset:
    """Generate velocity-to-position integration.

    Circular targets are interleaved as cos(x), sin(x), cos(y), sin(y), ...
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
    if target_mode == "raw":
        targets = positions
    elif target_mode == "circular":
        targets = torch.stack([torch.cos(positions), torch.sin(positions)], dim=-1).reshape(batch_size, length, 2 * dim)
    else:
        raise ValueError("target_mode must be 'raw' or 'circular'")
    return SequenceDataset(
        velocities.float(),
        targets.float(),
        f"path_integration_{dim}d",
        {
            "dim": dim,
            "boundary": boundary,
            "target_mode": target_mode,
            "positions": positions.float(),
        },
    )


def oracle_path_integration_predictions(dataset: SequenceDataset) -> torch.Tensor:
    """Exactly integrate the dataset velocities and return targets.

    This oracle is a dataset/evaluation sanity check. For circular targets it
    should match the synthetic target up to numerical precision.
    """

    dim = int(dataset.metadata["dim"])
    boundary = float(dataset.metadata["boundary"])
    positions = torch.remainder(torch.cumsum(dataset.inputs[..., :dim], dim=1), boundary)
    if dataset.metadata.get("target_mode") == "raw":
        return positions
    return torch.stack([torch.cos(positions), torch.sin(positions)], dim=-1).reshape(
        dataset.inputs.shape[0],
        dataset.inputs.shape[1],
        2 * dim,
    )
