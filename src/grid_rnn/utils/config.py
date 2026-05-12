"""Small dataclass configs shared by experiments."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainTestConfig:
    """Common splitting and readout settings for reservoir experiments."""

    train_fraction: float = 0.65
    washout: int = 50
    ridge_alpha: float = 1e-4
    seed: int = 0


@dataclass(frozen=True)
class BenchmarkSizeConfig:
    """Default sequence sizes for CPU-friendly benchmark scripts."""

    train_length: int = 700
    test_length: int = 400
    train_batch: int = 3
    test_batch: int = 2
