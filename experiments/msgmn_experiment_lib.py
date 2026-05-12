"""Shared helpers for MSGMN benchmark and ablation scripts."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import torch

from grid_reservoir.data import (
    SequenceDataset,
    generate_path_integration,
    oracle_path_integration_predictions,
)
from grid_reservoir.diagnostics import effective_rank, stability_report
from grid_reservoir.models import (
    OscillatoryGridConfig,
    OscillatoryGridReservoir,
    MSGMNConfig,
    MultiScaleGridMemoryNetwork,
)
from grid_reservoir.training import (
    DEFAULT_GROUP_WEIGHTS,
    circular_angle_rmse,
    evaluate_predictions,
    select_group_readout,
    select_readout,
)
from grid_reservoir.utils.config import RIDGE_ALPHAS
from mgrn_experiment_lib import RESULTS_DIR, benchmark_specs, make_esn, make_mgrn, write_json_csv


def make_osc_grid(input_dim: int, seed: int) -> OscillatoryGridReservoir:
    return OscillatoryGridReservoir(
        OscillatoryGridConfig(
            input_dim=input_dim,
            num_oscillators=48,
            features_per_module=24,
            rho_min=0.7,
            rho_max=0.999,
            omega_min=0.005,
            omega_max=2.5,
            seed=seed,
        )
    )


def make_msgmn(
    input_dim: int,
    seed: int,
    num_modules: int = 6,
    oscillators_per_module: int = 8,
    fourier_features_per_module: int = 8,
    include_raw_osc: bool = True,
    include_radius: bool = True,
    include_osc_sincos: bool = True,
    include_phase_sincos: bool = True,
    include_fourier_features: bool = True,
    include_osc_fourier: bool = True,
    include_phase_fourier: bool = True,
    include_cross_scale_beats: bool = True,
    beat_features_per_pair: int = 4,
    recurrent_coupling: bool = False,
    coupling_epsilon: float = 0.0,
    phase_input_scale: float = 0.18,
) -> MultiScaleGridMemoryNetwork:
    base_rhos = (0.70, 0.80, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999)
    rhos = base_rhos[:num_modules] if num_modules <= len(base_rhos) else None
    return MultiScaleGridMemoryNetwork(
        MSGMNConfig(
            input_dim=input_dim,
            num_modules=num_modules,
            oscillators_per_module=oscillators_per_module,
            phase_dim=2,
            rho_values=rhos,
            omega_min=0.005,
            omega_max=2.5,
            grid_scales=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
            input_scale=0.8,
            phase_input_scale=phase_input_scale,
            include_raw_osc=include_raw_osc,
            include_radius=include_radius,
            include_osc_sincos=include_osc_sincos,
            include_phase_sincos=include_phase_sincos,
            include_fourier_features=include_fourier_features,
            include_osc_fourier=include_osc_fourier,
            include_phase_fourier=include_phase_fourier,
            fourier_features_per_module=fourier_features_per_module,
            include_cross_scale_beats=include_cross_scale_beats,
            beat_features_per_pair=beat_features_per_pair,
            recurrent_coupling=recurrent_coupling,
            coupling_epsilon=coupling_epsilon,
            seed=seed,
        )
    )


def _group_norms(states: torch.Tensor, group_slices: dict[str, tuple[int, int]], washout: int) -> dict[str, float]:
    out = {}
    flat = states[:, washout:, :]
    for group, (start, end) in group_slices.items():
        out[f"group_norm_{group}"] = float(flat[..., start:end].pow(2).mean().sqrt().item())
    return out


def score_msgmn(
    model: MultiScaleGridMemoryNetwork,
    train_data: SequenceDataset,
    test_data: SequenceDataset,
    washout: int,
    seed: int,
    include_memory_capacity: bool,
    sweep_group_weights: bool = True,
    group_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    start = time.perf_counter()
    train_states = model.forward(train_data.inputs)
    test_states = model.forward(test_data.inputs)
    selection = select_group_readout(
        train_states=train_states,
        targets=train_data.targets,
        group_slices=model.feature_group_slices,
        washout=washout,
        alphas=RIDGE_ALPHAS,
        group_weights=group_weights,
        sweep_group_weights=sweep_group_weights,
        sweep_values={"osc": (1.0,), "phase": (0.3, 1.0), "beat": (0.0, 0.3, 1.0)}
        if sweep_group_weights
        else None,
    )
    train_time = time.perf_counter() - start
    test_features = selection.transform(test_states, model.feature_group_slices)
    pred = selection.readout.predict(test_features)
    metrics = evaluate_predictions(test_data.targets, pred, washout=washout, include_memory_capacity=include_memory_capacity)
    if test_data.metadata.get("target_mode") == "circular":
        metrics["circular_angle_rmse"] = circular_angle_rmse(pred, test_data.metadata["positions"], washout=washout)
    metrics.update(stability_report(test_features, washout=washout))
    metrics["effective_rank"] = effective_rank(test_features, washout=washout)
    metrics.update(_group_norms(test_states, model.feature_group_slices, washout=washout))
    return {
        "model": "msgmn",
        "seed": seed,
        "washout": washout,
        "reservoir_dim": model.reservoir_dim,
        "trainable_params": selection.readout.num_trainable_parameters,
        "train_time_sec": train_time,
        "best_alpha": selection.alpha,
        "selected_osc_weight": selection.group_weights.get("osc", DEFAULT_GROUP_WEIGHTS["osc_raw"]),
        "selected_phase_weight": selection.group_weights.get("phase", DEFAULT_GROUP_WEIGHTS["phase_sincos"]),
        "selected_beat_weight": selection.group_weights.get("beat", DEFAULT_GROUP_WEIGHTS["beat"]),
        "val_nrmse": selection.val_nrmse,
        **metrics,
    }


def score_plain_reservoir(
    name: str,
    reservoir: object,
    train_data: SequenceDataset,
    test_data: SequenceDataset,
    washout: int,
    seed: int,
    include_memory_capacity: bool,
) -> dict[str, Any]:
    start = time.perf_counter()
    train_states = reservoir.forward(train_data.inputs)  # type: ignore[attr-defined]
    test_states = reservoir.forward(test_data.inputs)  # type: ignore[attr-defined]
    selection = select_readout([train_states], train_data.targets, washout=washout, alphas=RIDGE_ALPHAS)
    train_time = time.perf_counter() - start
    test_features = selection.transform([test_states])
    pred = selection.readout.predict(test_features)
    metrics = evaluate_predictions(test_data.targets, pred, washout=washout, include_memory_capacity=include_memory_capacity)
    if test_data.metadata.get("target_mode") == "circular":
        metrics["circular_angle_rmse"] = circular_angle_rmse(pred, test_data.metadata["positions"], washout=washout)
    metrics.update(stability_report(test_features, washout=washout))
    return {
        "model": name,
        "seed": seed,
        "washout": washout,
        "reservoir_dim": int(reservoir.reservoir_dim),  # type: ignore[attr-defined]
        "trainable_params": selection.readout.num_trainable_parameters,
        "train_time_sec": train_time,
        "best_alpha": selection.alpha,
        "val_nrmse": selection.val_nrmse,
        **metrics,
    }


def path_oracle_record(test_data: SequenceDataset, washout: int) -> dict[str, Any]:
    pred = oracle_path_integration_predictions(test_data)
    metrics = evaluate_predictions(test_data.targets, pred, washout=washout)
    metrics["circular_angle_rmse"] = circular_angle_rmse(pred, test_data.metadata["positions"], washout=washout)
    return {
        "model": "path_oracle",
        "washout": washout,
        "reservoir_dim": 0,
        "trainable_params": 0,
        "train_time_sec": 0.0,
        "best_alpha": None,
        "val_nrmse": 0.0,
        **metrics,
    }


def run_msgmn_benchmark_suite(seed: int = 123, small: bool = False) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    specs = benchmark_specs(seed)
    if small:
        keep = {"narma_10", "delayed_memory_50", "quasiperiodic_h10", "path_integration_2d", "mackey_glass"}
        specs = [spec for spec in specs if spec[0] in keep]
    for benchmark, train_data, test_data, washout, include_mc in specs:
        input_dim = train_data.inputs.shape[-1]
        reservoirs = {
            "esn": make_esn(input_dim, seed),
            "osc_grid": make_osc_grid(input_dim, seed + 1),
            "independent_grid": make_mgrn(input_dim, seed + 2, coupling_strength=0.0, coupling_topology="none"),
            "mgrn": make_mgrn(input_dim, seed + 3, coupling_strength=0.03, coupling_topology="adjacent_plus_random"),
        }
        for name, reservoir in reservoirs.items():
            record = score_plain_reservoir(name, reservoir, train_data, test_data, washout, seed, include_mc)
            record["benchmark"] = benchmark
            for key in ("delay", "horizon", "target_mode"):
                if key in train_data.metadata:
                    record[key] = train_data.metadata[key]
            records.append(record)
            print(f"{benchmark:22s} {name:18s} nrmse={record['nrmse']:.4f}")
        msgmn = make_msgmn(input_dim, seed + 4)
        msgmn_record = score_msgmn(msgmn, train_data, test_data, washout, seed, include_mc)
        msgmn_record["benchmark"] = benchmark
        for key in ("delay", "horizon", "target_mode"):
            if key in train_data.metadata:
                msgmn_record[key] = train_data.metadata[key]
        records.append(msgmn_record)
        print(
            f"{benchmark:22s} {'msgmn':18s} nrmse={msgmn_record['nrmse']:.4f} "
            f"beat={msgmn_record['selected_beat_weight']:.2g} phase={msgmn_record['selected_phase_weight']:.2g}"
        )
        if benchmark == "path_integration_2d":
            oracle = path_oracle_record(test_data, washout)
            oracle["benchmark"] = benchmark
            oracle["target_mode"] = test_data.metadata.get("target_mode")
            records.append(oracle)
            print(f"{benchmark:22s} {'path_oracle':18s} nrmse={oracle['nrmse']:.6f}")
    write_json_csv(RESULTS_DIR / "msgmn_results.json", RESULTS_DIR / "msgmn_results.csv", records)
    _write_summary(records)
    return records


def _write_summary(records: list[dict[str, Any]]) -> None:
    rows = []
    for benchmark in sorted({row["benchmark"] for row in records}):
        subset = [row for row in records if row["benchmark"] == benchmark and row["model"] != "path_oracle"]
        if not subset:
            continue
        best = min(subset, key=lambda row: row["nrmse"])
        msgmn = next((row for row in subset if row["model"] == "msgmn"), None)
        rows.append(
            {
                "benchmark": benchmark,
                "best_model": best["model"],
                "best_nrmse": best["nrmse"],
                "msgmn_nrmse": None if msgmn is None else msgmn["nrmse"],
                "msgmn_rank": 1
                + sum(1 for row in subset if msgmn is not None and row["nrmse"] < msgmn["nrmse"]),
            }
        )
    write_json_csv(RESULTS_DIR / "msgmn_summary.json", RESULTS_DIR / "msgmn_summary.csv", rows)
