"""Delayed recall tasks."""

from __future__ import annotations

import torch

from grid_reservoir.data.synthetic import SequenceDataset


def generate_delayed_memory(
    length: int,
    delay: int,
    batch_size: int = 1,
    input_dim: int = 1,
    seed: int = 0,
) -> SequenceDataset:
    """Target is input from t-delay."""

    if delay <= 0 or length <= delay:
        raise ValueError("delay must be positive and smaller than length")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    inputs = 2.0 * torch.rand(batch_size, length, input_dim, generator=gen) - 1.0
    targets = torch.zeros_like(inputs)
    targets[:, delay:, :] = inputs[:, :-delay, :]
    return SequenceDataset(inputs.float(), targets.float(), f"delayed_memory_{delay}", {"delay": delay})
