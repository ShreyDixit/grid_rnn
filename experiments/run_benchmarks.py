"""Run the Multi-Scale Grid Memory Network benchmark suite.

The older GCRN smoke benchmark is in experiments/run_benchmarks_v2.py, and the
previous MGRN benchmark can be run with experiments/run_mgrn_benchmarks.py.
"""

from __future__ import annotations

import torch

from msgmn_experiment_lib import run_msgmn_benchmark_suite


def main() -> None:
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    run_msgmn_benchmark_suite(seed=123, small=False)


if __name__ == "__main__":
    main()
    raise SystemExit

'''Legacy code below is intentionally bypassed when this file is executed.

from __future__ import annotations

import csv
import json
from pathlib import Path
import time

import torch

from grid_rnn.data import (
    SequenceDataset,
    generate_delayed_memory,
    generate_mackey_glass,
    generate_narma,
    generate_path_integration,
    generate_quasiperiodic,
)
from grid_rnn.models import ESNConfig, EchoStateNetwork, GCRNConfig, GridCellReservoirNetwork, HybridReservoir
from grid_rnn.training.evaluation import evaluate_predictions, state_stability_summary
from grid_rnn.training.ridge import RidgeReadout
from grid_rnn.utils.seeding import set_global_seed

RESULTS_DIR = Path("results")


def _make_models(input_dim: int, seed: int) -> dict[str, object]:
    esn = EchoStateNetwork(
        ESNConfig(
            input_dim=input_dim,
            reservoir_size=128,
            spectral_radius=0.9,
            leak_rate=0.35,
            density=0.12,
            input_scale=0.6,
            seed=seed,
        )
    )
    gcrn = GridCellReservoirNetwork(
        GCRNConfig(
            input_dim=input_dim,
            num_modules=4,
            phase_dim=2,
            features_per_module=16,
            leak_rate=0.45,
            damping=0.012,
            input_coupling_scale=0.35,
            sparse_mixing=True,
            mixing_density=0.08,
            seed=seed + 1,
        )
    )
    hybrid = HybridReservoir(
        ESNConfig(
            input_dim=input_dim,
            reservoir_size=64,
            spectral_radius=0.85,
            leak_rate=0.35,
            density=0.15,
            input_scale=0.6,
            seed=seed + 2,
        ),
        GCRNConfig(
            input_dim=input_dim,
            num_modules=3,
            phase_dim=2,
            features_per_module=12,
            leak_rate=0.45,
            damping=0.012,
            input_coupling_scale=0.35,
            sparse_mixing=True,
            mixing_density=0.08,
            seed=seed + 3,
        ),
    )
    return {"esn": esn, "gcrn": gcrn, "hybrid": hybrid}


def _fit_and_score(
    reservoir: object,
    train_data: SequenceDataset,
    test_data: SequenceDataset,
    washout: int,
    include_memory_capacity: bool,
) -> dict[str, float | int]:
    start = time.perf_counter()
    train_states = reservoir.forward(train_data.inputs)  # type: ignore[attr-defined]
    readout = RidgeReadout(alpha=1e-4, fit_intercept=True, standardize=True)
    readout.fit(train_states, train_data.targets, washout=washout)
    train_time = time.perf_counter() - start
    test_states = reservoir.forward(test_data.inputs)  # type: ignore[attr-defined]
    predictions = readout.predict(test_states)
    metrics = evaluate_predictions(
        test_data.targets,
        predictions,
        washout=washout,
        include_memory_capacity=include_memory_capacity,
    )
    metrics.update(state_stability_summary(test_states, washout=washout))
    metrics["train_time_sec"] = train_time
    metrics["reservoir_dim"] = int(reservoir.reservoir_dim)  # type: ignore[attr-defined]
    metrics["trainable_params"] = readout.num_trainable_parameters
    return metrics


def _benchmark_specs(seed: int) -> list[tuple[str, SequenceDataset, SequenceDataset, int, bool]]:
    specs: list[tuple[str, SequenceDataset, SequenceDataset, int, bool]] = []
    for order in (10, 30):
        specs.append(
            (
                f"narma_{order}",
                generate_narma(order=order, length=900, batch_size=3, seed=seed + order),
                generate_narma(order=order, length=500, batch_size=2, seed=seed + order + 1000),
                max(80, order + 20),
                False,
            )
        )
    for delay in (10, 50, 100, 200):
        specs.append(
            (
                f"delayed_memory_{delay}",
                generate_delayed_memory(length=900, delay=delay, batch_size=3, seed=seed + delay),
                generate_delayed_memory(length=500, delay=delay, batch_size=2, seed=seed + delay + 1000),
                min(delay + 20, 250),
                True,
            )
        )
    for horizon in (1, 10):
        specs.append(
            (
                f"quasiperiodic_h{horizon}",
                generate_quasiperiodic(length=800, batch_size=3, horizon=horizon, seed=seed + horizon),
                generate_quasiperiodic(length=450, batch_size=2, horizon=horizon, seed=seed + horizon + 1000),
                60,
                False,
            )
        )
    specs.append(
        (
            "path_integration_2d",
            generate_path_integration(length=850, batch_size=3, dim=2, seed=seed + 20),
            generate_path_integration(length=450, batch_size=2, dim=2, seed=seed + 1020),
            60,
            False,
        )
    )
    specs.append(
        (
            "mackey_glass",
            generate_mackey_glass(length=850, batch_size=3, seed=seed + 30),
            generate_mackey_glass(length=450, batch_size=2, seed=seed + 1030),
            60,
            False,
        )
    )
    return specs


def _write_results(records: list[dict[str, object]]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    fieldnames = sorted({key for row in records for key in row})
    with (RESULTS_DIR / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def run_all(seed: int = 123) -> list[dict[str, object]]:
    """Run all default benchmark tasks."""

    set_global_seed(seed)
    records: list[dict[str, object]] = []
    for benchmark, train_data, test_data, washout, include_mc in _benchmark_specs(seed):
        input_dim = train_data.inputs.shape[-1]
        models = _make_models(input_dim=input_dim, seed=seed)
        for model_name, reservoir in models.items():
            metrics = _fit_and_score(
                reservoir=reservoir,
                train_data=train_data,
                test_data=test_data,
                washout=washout,
                include_memory_capacity=include_mc,
            )
            record: dict[str, object] = {
                "benchmark": benchmark,
                "model": model_name,
                "washout": washout,
                "seed": seed,
                "input_dim": input_dim,
                **metrics,
            }
            if "delay" in train_data.metadata:
                record["delay"] = train_data.metadata["delay"]
            if "horizon" in train_data.metadata:
                record["horizon"] = train_data.metadata["horizon"]
            records.append(record)
            print(
                f"{benchmark:22s} {model_name:6s} "
                f"mse={record['mse']:.5f} nrmse={record['nrmse']:.4f} "
                f"dim={record['reservoir_dim']}"
            )
    _write_results(records)
    return records


if __name__ == "__main__":
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    run_all()
'''
