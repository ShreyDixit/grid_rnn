"""Run v2 benchmark comparisons for ESN, phase GCRN, and oscillatory grids."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time
from typing import Any

import torch

from grid_rnn.data import (
    SequenceDataset,
    generate_delayed_memory,
    generate_mackey_glass,
    generate_narma,
    generate_path_integration,
    generate_quasiperiodic,
)
from grid_rnn.models import (
    ESNConfig,
    EchoStateNetwork,
    GCRNConfig,
    GridCellReservoirNetwork,
    OscillatoryGridConfig,
    OscillatoryGridReservoir,
)
from grid_rnn.training.evaluation import circular_angle_rmse, evaluate_predictions, state_stability_summary
from grid_rnn.training.selection import DEFAULT_GAMMAS, DEFAULT_RIDGE_ALPHAS, select_ridge_readout
from grid_rnn.utils.seeding import set_global_seed

RESULTS_DIR = Path("results")
DELAYS = (1, 2, 5, 10, 20, 50, 100, 200)


def _make_reservoirs(input_dim: int, seed: int) -> dict[str, object]:
    return {
        "esn": EchoStateNetwork(
            ESNConfig(
                input_dim=input_dim,
                reservoir_size=128,
                spectral_radius=0.9,
                leak_rate=0.35,
                density=0.12,
                input_scale=0.6,
                seed=seed,
            )
        ),
        "phase_gcrn": GridCellReservoirNetwork(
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
        ),
        "osc_grid": OscillatoryGridReservoir(
            OscillatoryGridConfig(
                input_dim=input_dim,
                num_modules=6,
                features_per_module=16,
                rho_values=(0.7, 0.8, 0.9, 0.95, 0.98, 0.995),
                omega_values=(0.05, 0.11, 0.23, 0.47, 0.91, 1.73),
                input_scale=0.8,
                feature_frequency_scale=0.8,
                seed=seed + 2,
            )
        ),
    }


def _compute_states(
    reservoirs: dict[str, object],
    train_data: SequenceDataset,
    test_data: SequenceDataset,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    states: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, reservoir in reservoirs.items():
        states[name] = (
            reservoir.forward(train_data.inputs),  # type: ignore[attr-defined]
            reservoir.forward(test_data.inputs),  # type: ignore[attr-defined]
        )
    return states


def _model_blocks() -> dict[str, tuple[list[str], bool]]:
    return {
        "esn": (["esn"], False),
        "phase_gcrn": (["phase_gcrn"], False),
        "osc_grid": (["osc_grid"], False),
        "esn_plus_phase_gcrn": (["esn", "phase_gcrn"], True),
        "esn_plus_osc_grid": (["esn", "osc_grid"], True),
    }


def _path_trajectory_record(
    model_name: str,
    prediction: torch.Tensor,
    dataset: SequenceDataset,
    washout: int,
) -> dict[str, Any]:
    positions = dataset.metadata["positions"][0, washout:, :].detach().cpu()
    dim = int(dataset.metadata["dim"])
    pred_pairs = prediction[0, washout:, :].detach().cpu().reshape(-1, dim, 2)
    pred_angles = torch.atan2(pred_pairs[..., 1], pred_pairs[..., 0])
    return {"model": model_name, "target": positions.tolist(), "prediction": pred_angles.tolist()}


def _score_models(
    benchmark: str,
    train_data: SequenceDataset,
    test_data: SequenceDataset,
    washout: int,
    seed: int,
    include_memory_capacity: bool,
    keep_path_trajectories: bool = False,
    model_filter: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    reservoirs = _make_reservoirs(input_dim=train_data.inputs.shape[-1], seed=seed)
    states = _compute_states(reservoirs, train_data, test_data)
    records: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    trajectories: list[dict[str, Any]] = []

    for model_name, (block_names, use_gamma) in _model_blocks().items():
        if model_filter is not None and model_name not in model_filter:
            continue
        train_blocks = [states[name][0] for name in block_names]
        test_blocks = [states[name][1] for name in block_names]
        start = time.perf_counter()
        selection = select_ridge_readout(
            train_blocks=train_blocks,
            targets=train_data.targets,
            washout=washout,
            alphas=DEFAULT_RIDGE_ALPHAS,
            gammas=DEFAULT_GAMMAS if use_gamma else None,
            validation_fraction=0.25,
        )
        train_time = time.perf_counter() - start
        test_features = selection.transform(test_blocks)
        prediction = selection.readout.predict(test_features)
        metrics = evaluate_predictions(
            test_data.targets,
            prediction,
            washout=washout,
            include_memory_capacity=include_memory_capacity,
        )
        if test_data.metadata.get("target_mode") == "circular":
            metrics["circular_angle_rmse"] = circular_angle_rmse(
                prediction,
                test_data.metadata["positions"],
                washout=washout,
            )
        metrics.update(state_stability_summary(test_features, washout=washout))
        reservoir_dim = int(sum(test_block.shape[-1] for test_block in test_blocks))
        record: dict[str, Any] = {
            "benchmark": benchmark,
            "model": model_name,
            "washout": washout,
            "seed": seed,
            "input_dim": train_data.inputs.shape[-1],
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
        records.append(record)
        traces.extend({"benchmark": benchmark, "model": model_name, **item} for item in selection.trace)
        if keep_path_trajectories and test_data.metadata.get("target_mode") == "circular":
            trajectories.append(_path_trajectory_record(model_name, prediction, test_data, washout=washout))
        gamma_text = "" if selection.gamma is None else f" gamma={selection.gamma:g}"
        print(
            f"{benchmark:22s} {model_name:20s} "
            f"mse={record['mse']:.5f} nrmse={record['nrmse']:.4f} "
            f"alpha={selection.alpha:g}{gamma_text}"
        )
    return records, traces, trajectories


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
            generate_path_integration(length=850, batch_size=3, dim=2, seed=seed + 20, target_mode="circular"),
            generate_path_integration(length=450, batch_size=2, dim=2, seed=seed + 1020, target_mode="circular"),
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


def _write_table(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in records for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def _write_outputs(
    records: list[dict[str, Any]],
    traces: list[dict[str, Any]],
    memory_records: list[dict[str, Any]],
    path_trajectories: list[dict[str, Any]],
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "results_v2.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (RESULTS_DIR / "selection_v2.json").write_text(json.dumps(traces, indent=2), encoding="utf-8")
    (RESULTS_DIR / "memory_probe_v2.json").write_text(json.dumps(memory_records, indent=2), encoding="utf-8")
    (RESULTS_DIR / "path_trajectories_v2.json").write_text(json.dumps(path_trajectories, indent=2), encoding="utf-8")
    _write_table(RESULTS_DIR / "results_v2.csv", records)
    _write_table(RESULTS_DIR / "selection_v2.csv", traces)
    _write_table(RESULTS_DIR / "memory_probe_v2.csv", memory_records)


def run_memory_probe(seed: int = 123) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    memory_records: list[dict[str, Any]] = []
    memory_traces: list[dict[str, Any]] = []
    for delay in DELAYS:
        records, traces, _ = _score_models(
            benchmark=f"memory_probe_{delay}",
            train_data=generate_delayed_memory(length=900, delay=delay, batch_size=3, seed=seed + 2000 + delay),
            test_data=generate_delayed_memory(length=500, delay=delay, batch_size=2, seed=seed + 3000 + delay),
            washout=min(delay + 20, 250),
            seed=seed,
            include_memory_capacity=True,
            model_filter={"esn", "phase_gcrn", "osc_grid", "esn_plus_osc_grid"},
        )
        memory_records.extend(records)
        memory_traces.extend(traces)
    return memory_records, memory_traces


def run_all(seed: int = 123) -> list[dict[str, Any]]:
    set_global_seed(seed)
    records: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    trajectories: list[dict[str, Any]] = []
    for benchmark, train_data, test_data, washout, include_mc in _benchmark_specs(seed):
        task_records, task_traces, task_trajectories = _score_models(
            benchmark=benchmark,
            train_data=train_data,
            test_data=test_data,
            washout=washout,
            seed=seed,
            include_memory_capacity=include_mc,
            keep_path_trajectories=benchmark == "path_integration_2d",
        )
        records.extend(task_records)
        traces.extend(task_traces)
        trajectories.extend(task_trajectories)
    memory_records, memory_traces = run_memory_probe(seed=seed)
    traces.extend(memory_traces)
    _write_outputs(records, traces, memory_records, trajectories)
    return records


if __name__ == "__main__":
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    run_all()
