"""Mackey-Glass chaotic time-series task."""

from __future__ import annotations

import numpy as np
import torch

from grid_reservoir.data.synthetic import SequenceDataset


def generate_mackey_glass(
    length: int,
    batch_size: int = 1,
    tau: int = 17,
    seed: int = 0,
    warmup: int = 200,
) -> SequenceDataset:
    """Generate normalized Mackey-Glass one-step prediction sequences."""

    rng = np.random.default_rng(seed)
    total = length + warmup + 1
    xs, ys = [], []
    for _ in range(batch_size):
        x = 1.2 + 0.05 * rng.normal(size=total + tau + 1)
        for t in range(tau, total + tau):
            delayed = x[t - tau]
            dx = 0.2 * delayed / (1.0 + delayed**10.0) - 0.1 * x[t]
            x[t + 1] = x[t] + dx
        series = x[tau + warmup : tau + warmup + length + 1]
        series = (series - np.mean(series)) / max(float(np.std(series)), 1e-8)
        xs.append(series[:-1])
        ys.append(series[1:])
    inputs = torch.tensor(np.asarray(xs), dtype=torch.float32).unsqueeze(-1)
    targets = torch.tensor(np.asarray(ys), dtype=torch.float32).unsqueeze(-1)
    return SequenceDataset(inputs, targets, "mackey_glass", {"tau": tau})
