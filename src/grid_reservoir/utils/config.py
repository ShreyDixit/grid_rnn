"""Shared experiment configuration constants."""

from __future__ import annotations

RIDGE_ALPHAS: tuple[float, ...] = (
    1e-8,
    1e-7,
    1e-6,
    1e-5,
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
    10.0,
)

HYBRID_GAMMAS: tuple[float, ...] = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)

MEMORY_DELAYS: tuple[int, ...] = (1, 2, 5, 10, 20, 50, 100, 200)

COUPLING_STRENGTHS: tuple[float, ...] = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3)

COUPLING_TOPOLOGIES: tuple[str, ...] = (
    "none",
    "adjacent",
    "ring",
    "random_sparse",
    "adjacent_plus_random",
    "hub",
)
