"""NARMA reservoir-computing benchmarks."""

from __future__ import annotations

import torch

from grid_reservoir.data.synthetic import SequenceDataset


def generate_narma(order: int, length: int, batch_size: int = 1, seed: int = 0) -> SequenceDataset:
    """Generate NARMA-N sequences."""

    if order <= 1:
        raise ValueError("order must be greater than 1")
    if length <= order + 1:
        raise ValueError("length must be larger than order + 1")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    u = 0.5 * torch.rand(batch_size, length, 1, generator=gen)
    y = torch.zeros(batch_size, length, 1)
    if order <= 10:
        autoreg, nonlinear, input_gain, bias = 0.3, 0.05, 1.5, 0.1
    else:
        autoreg, nonlinear, input_gain, bias = 0.2, 0.004, 1.5, 0.001
    for t in range(order - 1, length - 1):
        history = y[:, t - order + 1 : t + 1, 0].sum(dim=1, keepdim=True)
        y[:, t + 1, :] = (
            autoreg * y[:, t, :]
            + nonlinear * y[:, t, :] * history
            + input_gain * u[:, t - order + 1, :] * u[:, t, :]
            + bias
        )
    return SequenceDataset(u.float(), y.float(), f"narma_{order}", {"order": order})
