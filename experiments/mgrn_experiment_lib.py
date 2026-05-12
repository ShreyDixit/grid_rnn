"""Shared experiment helpers for Modular Grid Reservoir Network scripts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time
from typing import Any

import torch

from grid_reservoir.data import (
    SequenceDataset,
    generate_delayed_memory,
    generate_mackey_glass,
    generate_narma,
    generate_path_integration,
    generate_quasiperiodic,
)
from grid_reservoir.diagnostics import stability_report
from grid_reservoir.models import ESNConfig, EchoStateNetwork, MGRNConfig, ModularGridReservoir
from grid_reservoir.training import circular_angle_rmse, evaluate_predictions, select_readout
from grid_reservoir.utils.config import HYBRID_GAMMAS, MEMORY_DELAYS, RIDGE_ALPHAS

RESULTS_DIR = Path("results")


def make_esn(input_dim: int, seed: int) -> EchoStateNetwork:
    return EchoStateNetwork(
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


def make_mgrn(
    input_dim: int,
    seed: int,
    coupling_strength: float = 0.03,
    coupling_topology: str = "adjacent_plus_random",
    num_modules: int = 4,
    oscillators_per_module: int = 8,
    features_per_module: int = 12,
    feature_mode: str = "raw_phase_fourier",
) -> ModularGridReservoir:
    include_raw = feature_mode in {"raw", "raw_phase", "raw_fourier", "raw_phase_fourier"}
    include_phase = feature_mode in {"raw_phase", "raw_phase_fourier"}
    include_fourier = feature_mode in {"fourier", "raw_fourier", "raw_phase_fourier"}
    base_rhos = (0.7, 0.8, 0.9, 0.95, 0.98, 0.995, 0.992, 0.985)
    rho_values = base_rhos[:oscillators_per_module] if oscillators_per_module <= len(base_rhos) else None
    return ModularGridReservoir(
        MGRNConfig(
            input_dim=input_dim,
            num_modules=num_modules,
            oscillators_per_module=oscillators_per_module,
            features_per_module=features_per_module,
            rho_values=rho_values,
            input_scale=0.8,
            coupling_strength=coupling_strength,
            coupling_topology=coupling_topology,
            coupling_density=0.18,
            include_raw_state=include_raw,
            include_radius=True,
            include_phase=False,
            include_phase_sincos=include_phase,
            include_fourier_features=include_fourier,
            seed=seed,
        )
    )


def make_model_states(
    train_data: SequenceDataset,
    test_data: SequenceDataset,
    seed: int,
) -> dict[str, tuple[list[torch.Tensor], list[torch.Tensor], bool, int]]:
    input_dim = train_data.inputs.shape[-1]
    esn = make_esn(input_dim, seed)
    independent = make_mgrn(input_dim, seed + 1, coupling_strength=0.0, coupling_topology="none")
    mgrn = make_mgrn(input_dim, seed + 2, coupling_strength=0.03, coupling_topology="adjacent_plus_random")
    train_esn, test_esn = esn.forward(train_data.inputs), esn.forward(test_data.inputs)
    train_ind, test_ind = independent.forward(train_data.inputs), independent.forward(test_data.inputs)
    train_mgrn, test_mgrn = mgrn.forward(train_data.inputs), mgrn.forward(test_data.inputs)
    return {
        "esn": ([train_esn], [test_esn], False, esn.reservoir_dim),
        "independent_grid": ([train_ind], [test_ind], False, independent.reservoir_dim),
        "mgrn": ([train_mgrn], [test_mgrn], False, mgrn.reservoir_dim),
        "esn_plus_mgrn": ([train_esn, train_mgrn], [test_esn, test_mgrn], True, esn.reservoir_dim + mgrn.reservoir_dim),
    }


def score_state_blocks(
    model_name: str,
    train_blocks: list[torch.Tensor],
    test_blocks: list[torch.Tensor],
    train_data: SequenceDataset,
    test_data: SequenceDataset,
    washout: int,
    reservoir_dim: int,
    seed: int,
    include_memory_capacity: bool,
    use_gamma: bool,
) -> dict[str, Any]:
    start = time.perf_counter()
    selection = select_readout(
        train_blocks=train_blocks,
        targets=train_data.targets,
        washout=washout,
        alphas=RIDGE_ALPHAS,
        gammas=HYBRID_GAMMAS if use_gamma else None,
    )
    train_time = time.perf_counter() - start
    test_features = selection.transform(test_blocks)
    prediction = selection.readout.predict(test_features)
    metrics = evaluate_predictions(test_data.targets, prediction, washout=washout, include_memory_capacity=include_memory_capacity)
    if test_data.metadata.get("target_mode") == "circular":
        metrics["circular_angle_rmse"] = circular_angle_rmse(prediction, test_data.metadata["positions"], washout=washout)
    metrics.update(stability_report(test_features, washout=washout))
    record: dict[str, Any] = {
        "model": model_name,
        "seed": seed,
        "washout": washout,
        "reservoir_dim": reservoir_dim,
        "trainable_params": selection.readout.num_trainable_parameters,
        "train_time_sec": train_time,
        "best_alpha": selection.alpha,
        "best_gamma": selection.gamma,
        "val_nrmse": selection.val_nrmse,
        **metrics,
    }
    for key in ("delay", "horizon", "target_mode"):
        if key in train_data.metadata:
            record[key] = train_data.metadata[key]
    return record


def benchmark_specs(seed: int) -> list[tuple[str, SequenceDataset, SequenceDataset, int, bool]]:
    specs: list[tuple[str, SequenceDataset, SequenceDataset, int, bool]] = []
    for order in (10, 30):
        specs.append(
            (
                f"narma_{order}",
                generate_narma(order=order, length=760, batch_size=3, seed=seed + order),
                generate_narma(order=order, length=420, batch_size=2, seed=seed + 1000 + order),
                max(80, order + 20),
                False,
            )
        )
    for delay in MEMORY_DELAYS:
        specs.append(
            (
                f"delayed_memory_{delay}",
                generate_delayed_memory(length=760, delay=delay, batch_size=3, seed=seed + delay),
                generate_delayed_memory(length=420, delay=delay, batch_size=2, seed=seed + 1000 + delay),
                min(delay + 20, 260),
                True,
            )
        )
    for horizon in (1, 10, 50):
        specs.append(
            (
                f"quasiperiodic_h{horizon}",
                generate_quasiperiodic(length=720, batch_size=3, horizon=horizon, seed=seed + horizon),
                generate_quasiperiodic(length=400, batch_size=2, horizon=horizon, seed=seed + 1000 + horizon),
                60,
                False,
            )
        )
    specs.append(
        (
            "path_integration_2d",
            generate_path_integration(length=720, batch_size=3, dim=2, seed=seed + 50, target_mode="circular"),
            generate_path_integration(length=400, batch_size=2, dim=2, seed=seed + 1050, target_mode="circular"),
            60,
            False,
        )
    )
    specs.append(
        (
            "mackey_glass",
            generate_mackey_glass(length=720, batch_size=3, seed=seed + 60),
            generate_mackey_glass(length=400, batch_size=2, seed=seed + 1060),
            60,
            False,
        )
    )
    return specs


def write_json_csv(json_path: Path, csv_path: Path, records: list[dict[str, Any]]) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    if not records:
        return
    fields = sorted({key for row in records for key in row})
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def run_benchmark_suite(seed: int = 123) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for benchmark, train_data, test_data, washout, include_mc in benchmark_specs(seed):
        states = make_model_states(train_data, test_data, seed=seed)
        for model_name, (train_blocks, test_blocks, use_gamma, reservoir_dim) in states.items():
            record = score_state_blocks(
                model_name=model_name,
                train_blocks=train_blocks,
                test_blocks=test_blocks,
                train_data=train_data,
                test_data=test_data,
                washout=washout,
                reservoir_dim=reservoir_dim,
                seed=seed,
                include_memory_capacity=include_mc,
                use_gamma=use_gamma,
            )
            record["benchmark"] = benchmark
            records.append(record)
            gamma = "" if record["best_gamma"] is None else f" gamma={record['best_gamma']:g}"
            print(
                f"{benchmark:22s} {model_name:18s} "
                f"nrmse={record['nrmse']:.4f} alpha={record['best_alpha']:g}{gamma}"
            )
    write_json_csv(RESULTS_DIR / "results.json", RESULTS_DIR / "results.csv", records)
    return records
