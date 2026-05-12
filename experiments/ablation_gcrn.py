"""Small GCRN ablations for module count, phase dimension, leak, and features."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time

import torch

from grid_rnn.data import SequenceDataset, generate_path_integration, generate_quasiperiodic
from grid_rnn.models import ESNConfig, EchoStateNetwork, GCRNConfig, GridCellReservoirNetwork, HybridReservoir
from grid_rnn.training.evaluation import evaluate_predictions, state_stability_summary
from grid_rnn.training.ridge import RidgeReadout
from grid_rnn.utils.seeding import set_global_seed

RESULTS_DIR = Path("results")


def _score(
    reservoir: object,
    train_data: SequenceDataset,
    test_data: SequenceDataset,
    washout: int,
) -> dict[str, float | int]:
    start = time.perf_counter()
    train_states = reservoir.forward(train_data.inputs)  # type: ignore[attr-defined]
    readout = RidgeReadout(alpha=1e-4, standardize=True).fit(train_states, train_data.targets, washout=washout)
    train_time = time.perf_counter() - start
    test_states = reservoir.forward(test_data.inputs)  # type: ignore[attr-defined]
    pred = readout.predict(test_states)
    metrics = evaluate_predictions(test_data.targets, pred, washout=washout)
    metrics.update(state_stability_summary(test_states, washout=washout))
    metrics["train_time_sec"] = train_time
    metrics["reservoir_dim"] = int(reservoir.reservoir_dim)  # type: ignore[attr-defined]
    metrics["trainable_params"] = readout.num_trainable_parameters
    return metrics


def _tasks(seed: int) -> list[tuple[str, SequenceDataset, SequenceDataset, int]]:
    return [
        (
            "quasiperiodic_h10",
            generate_quasiperiodic(length=650, batch_size=3, horizon=10, seed=seed + 1),
            generate_quasiperiodic(length=350, batch_size=2, horizon=10, seed=seed + 101),
            50,
        ),
        (
            "path_integration_2d",
            generate_path_integration(length=650, batch_size=3, dim=2, seed=seed + 2),
            generate_path_integration(length=350, batch_size=2, dim=2, seed=seed + 102),
            50,
        ),
    ]


def _gcrn(input_dim: int, seed: int, **overrides: object) -> GridCellReservoirNetwork:
    params = {
        "input_dim": input_dim,
        "num_modules": 4,
        "phase_dim": 2,
        "features_per_module": 14,
        "leak_rate": 0.45,
        "damping": 0.012,
        "input_coupling_scale": 0.35,
        "module_scale_max": 6.0,
        "sparse_mixing": True,
        "mixing_density": 0.08,
        "seed": seed,
    }
    params.update(overrides)
    return GridCellReservoirNetwork(GCRNConfig(**params))


def _variants(input_dim: int, seed: int) -> list[tuple[str, str, object]]:
    variants: list[tuple[str, str, object]] = []
    for value in (1, 2, 4, 6):
        variants.append(("num_modules", str(value), _gcrn(input_dim, seed, num_modules=value)))
    for value in (1, 2, 3):
        variants.append(("phase_dim", str(value), _gcrn(input_dim, seed + 10, phase_dim=value)))
    for value in (0.2, 0.45, 0.8):
        variants.append(("leak_rate", str(value), _gcrn(input_dim, seed + 20, leak_rate=value)))
    for value in (0.1, 0.35, 0.7):
        variants.append(("input_coupling_scale", str(value), _gcrn(input_dim, seed + 30, input_coupling_scale=value)))
    for value in (2.0, 6.0, 12.0):
        variants.append(("module_scale_max", str(value), _gcrn(input_dim, seed + 40, module_scale_max=value)))
    variants.append(("grid_features", "on", _gcrn(input_dim, seed + 50, include_grid_features=True)))
    variants.append(("grid_features", "off", _gcrn(input_dim, seed + 51, include_grid_features=False)))
    variants.append(("model", "gcrn", _gcrn(input_dim, seed + 60)))
    variants.append(
        (
            "model",
            "esn",
            EchoStateNetwork(
                ESNConfig(input_dim=input_dim, reservoir_size=128, spectral_radius=0.9, leak_rate=0.35, seed=seed + 61)
            ),
        )
    )
    variants.append(
        (
            "model",
            "hybrid",
            HybridReservoir(
                ESNConfig(input_dim=input_dim, reservoir_size=64, spectral_radius=0.85, leak_rate=0.35, seed=seed + 62),
                GCRNConfig(
                    input_dim=input_dim,
                    num_modules=3,
                    phase_dim=2,
                    features_per_module=12,
                    damping=0.012,
                    sparse_mixing=True,
                    seed=seed + 63,
                ),
            ),
        )
    )
    return variants


def run(seed: int = 321) -> list[dict[str, object]]:
    set_global_seed(seed)
    records: list[dict[str, object]] = []
    for task_name, train_data, test_data, washout in _tasks(seed):
        input_dim = train_data.inputs.shape[-1]
        for ablation, value, reservoir in _variants(input_dim, seed):
            metrics = _score(reservoir, train_data, test_data, washout)
            record: dict[str, object] = {
                "task": task_name,
                "ablation": ablation,
                "value": value,
                "washout": washout,
                "seed": seed,
                **metrics,
            }
            records.append(record)
            print(f"{task_name:20s} {ablation:22s} {value:8s} nrmse={record['nrmse']:.4f}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "ablation_gcrn.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    fields = sorted({key for row in records for key in row})
    with (RESULTS_DIR / "ablation_gcrn.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    return records


if __name__ == "__main__":
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    run()
