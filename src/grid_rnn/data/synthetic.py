"""Interpretable synthetic sequence tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class SequenceDataset:
    """Container for batched temporal inputs and targets."""

    inputs: torch.Tensor
    targets: torch.Tensor
    name: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _torch_generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed)


def generate_delayed_memory(
    length: int,
    delay: int,
    batch_size: int = 1,
    input_dim: int = 1,
    seed: int = 0,
    noise_std: float = 0.0,
) -> SequenceDataset:
    """Generate a delayed recall task.

    The target at time t is the input value from t - delay. This is a direct
    probe of linear memory over a specified horizon.
    """

    if delay <= 0:
        raise ValueError("delay must be positive")
    if length <= delay:
        raise ValueError("length must be larger than delay")
    gen = _torch_generator(seed)
    inputs = 2.0 * torch.rand(batch_size, length, input_dim, generator=gen) - 1.0
    targets = torch.zeros_like(inputs)
    targets[:, delay:, :] = inputs[:, :-delay, :]
    if noise_std > 0.0:
        targets = targets + noise_std * torch.randn(targets.shape, generator=gen)
    return SequenceDataset(
        inputs=inputs.float(),
        targets=targets.float(),
        name=f"delayed_memory_{delay}",
        metadata={"delay": delay},
    )


def generate_quasiperiodic(
    length: int,
    batch_size: int = 1,
    n_components: int = 4,
    horizon: int = 1,
    seed: int = 0,
    noise_std: float = 0.0,
) -> SequenceDataset:
    """Generate sums of incommensurate sinusoids for prediction.

    Each batch item receives random component phases. Inputs are signal values
    at t, targets are values at t + horizon.
    """

    if horizon <= 0:
        raise ValueError("horizon must be positive")
    total = length + horizon
    rng = np.random.default_rng(seed)
    base_freqs = np.array([0.017, 0.031 * math.sqrt(2.0), 0.047 * math.pi, 0.071])
    if n_components > len(base_freqs):
        extras = rng.uniform(0.011, 0.089, size=n_components - len(base_freqs))
        freqs = np.concatenate([base_freqs, extras])
    else:
        freqs = base_freqs[:n_components]
    t = np.arange(total, dtype=np.float64)
    inputs = []
    targets = []
    for _ in range(batch_size):
        phases = rng.uniform(0.0, 2.0 * math.pi, size=n_components)
        amplitudes = rng.uniform(0.4, 1.0, size=n_components)
        signal = np.zeros(total, dtype=np.float64)
        for amp, freq, phase in zip(amplitudes, freqs, phases, strict=True):
            signal += amp * np.sin(2.0 * math.pi * freq * t + phase)
        signal = signal / np.maximum(np.std(signal), 1e-8)
        if noise_std > 0.0:
            signal = signal + rng.normal(0.0, noise_std, size=signal.shape)
        inputs.append(signal[:length])
        targets.append(signal[horizon : horizon + length])
    x = torch.tensor(np.asarray(inputs), dtype=torch.float32).unsqueeze(-1)
    y = torch.tensor(np.asarray(targets), dtype=torch.float32).unsqueeze(-1)
    return SequenceDataset(
        inputs=x,
        targets=y,
        name=f"quasiperiodic_h{horizon}",
        metadata={"horizon": horizon, "frequencies": freqs.tolist()},
    )


def generate_mackey_glass(
    length: int,
    batch_size: int = 1,
    tau: int = 17,
    seed: int = 0,
    warmup: int = 200,
    beta: float = 0.2,
    gamma: float = 0.1,
    exponent: float = 10.0,
) -> SequenceDataset:
    """Generate a Mackey-Glass chaotic time-series one-step task."""

    rng = np.random.default_rng(seed)
    total = length + warmup + 1
    all_inputs = []
    all_targets = []
    for _ in range(batch_size):
        history = 1.2 + 0.05 * rng.normal(size=total + tau + 1)
        x = history.copy()
        for t in range(tau, total + tau):
            delayed = x[t - tau]
            dx = beta * delayed / (1.0 + delayed**exponent) - gamma * x[t]
            x[t + 1] = x[t] + dx
        series = x[tau + warmup : tau + warmup + length + 1]
        series = (series - np.mean(series)) / np.maximum(np.std(series), 1e-8)
        all_inputs.append(series[:-1])
        all_targets.append(series[1:])
    inputs = torch.tensor(np.asarray(all_inputs), dtype=torch.float32).unsqueeze(-1)
    targets = torch.tensor(np.asarray(all_targets), dtype=torch.float32).unsqueeze(-1)
    return SequenceDataset(
        inputs=inputs,
        targets=targets,
        name="mackey_glass",
        metadata={"tau": tau},
    )
