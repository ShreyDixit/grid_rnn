"""Quasiperiodic prediction tasks."""

from __future__ import annotations

import math

import numpy as np
import torch

from grid_reservoir.data.synthetic import SequenceDataset


def generate_quasiperiodic(
    length: int,
    batch_size: int = 1,
    n_components: int = 4,
    horizon: int = 1,
    seed: int = 0,
) -> SequenceDataset:
    """Generate sums of incommensurate sinusoids."""

    if horizon <= 0:
        raise ValueError("horizon must be positive")
    rng = np.random.default_rng(seed)
    total = length + horizon
    base = np.array([0.017, 0.031 * math.sqrt(2.0), 0.047 * math.pi, 0.071], dtype=np.float64)
    if n_components > len(base):
        freqs = np.concatenate([base, rng.uniform(0.011, 0.089, size=n_components - len(base))])
    else:
        freqs = base[:n_components]
    t = np.arange(total, dtype=np.float64)
    xs, ys = [], []
    for _ in range(batch_size):
        phases = rng.uniform(0.0, 2.0 * math.pi, size=n_components)
        amps = rng.uniform(0.4, 1.0, size=n_components)
        signal = np.zeros(total, dtype=np.float64)
        for amp, freq, phase in zip(amps, freqs, phases, strict=True):
            signal += amp * np.sin(2.0 * math.pi * freq * t + phase)
        signal = signal / max(float(np.std(signal)), 1e-8)
        xs.append(signal[:length])
        ys.append(signal[horizon : horizon + length])
    inputs = torch.tensor(np.asarray(xs), dtype=torch.float32).unsqueeze(-1)
    targets = torch.tensor(np.asarray(ys), dtype=torch.float32).unsqueeze(-1)
    return SequenceDataset(inputs, targets, f"quasiperiodic_h{horizon}", {"horizon": horizon})
