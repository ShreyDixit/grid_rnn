"""Delay-memory probe diagnostics."""

from __future__ import annotations

from typing import Any

import torch

from grid_reservoir.data.delayed_memory import generate_delayed_memory
from grid_reservoir.training.evaluation import evaluate_predictions
from grid_reservoir.training.normalization import select_readout
from grid_reservoir.utils.config import MEMORY_DELAYS, RIDGE_ALPHAS


def run_memory_probe(
    reservoir: object,
    delays: tuple[int, ...] = MEMORY_DELAYS,
    length: int = 700,
    test_length: int = 400,
    batch_size: int = 3,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Train readouts from h[t] to u[t-delay] and report R^2-like capacity."""

    records: list[dict[str, Any]] = []
    for delay in delays:
        train = generate_delayed_memory(length=length, delay=delay, batch_size=batch_size, seed=seed + delay)
        test = generate_delayed_memory(length=test_length, delay=delay, batch_size=2, seed=seed + 1000 + delay)
        washout = min(delay + 20, test_length - 1)
        train_states = reservoir.forward(train.inputs)  # type: ignore[attr-defined]
        test_states = reservoir.forward(test.inputs)  # type: ignore[attr-defined]
        selection = select_readout([train_states], train.targets, washout=washout, alphas=RIDGE_ALPHAS)
        pred = selection.readout.predict(selection.transform([test_states]))
        metrics = evaluate_predictions(test.targets, pred, washout=washout, include_memory_capacity=True)
        records.append(
            {
                "delay": delay,
                "mse": metrics["mse"],
                "nrmse": metrics["nrmse"],
                "memory_capacity": metrics["memory_capacity"],
                "best_alpha": selection.alpha,
            }
        )
    return records
