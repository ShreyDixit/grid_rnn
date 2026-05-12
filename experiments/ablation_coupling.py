"""Ablate MGRN coupling strength and topology."""

from __future__ import annotations

import torch

from grid_reservoir.data import generate_delayed_memory, generate_path_integration, generate_quasiperiodic
from grid_reservoir.diagnostics import effective_rank
from grid_reservoir.training import circular_angle_rmse, evaluate_predictions, select_readout
from grid_reservoir.utils.config import COUPLING_STRENGTHS, COUPLING_TOPOLOGIES, RIDGE_ALPHAS
from mgrn_experiment_lib import RESULTS_DIR, make_mgrn, write_json_csv


def _score_task(task_name: str, train_data, test_data, washout: int, seed: int, topology: str, epsilon: float) -> dict:
    model = make_mgrn(
        input_dim=train_data.inputs.shape[-1],
        seed=seed,
        coupling_strength=epsilon,
        coupling_topology=topology,
        num_modules=4,
        oscillators_per_module=8,
    )
    train_states = model.forward(train_data.inputs)
    test_states = model.forward(test_data.inputs)
    selection = select_readout([train_states], train_data.targets, washout=washout, alphas=RIDGE_ALPHAS)
    test_features = selection.transform([test_states])
    pred = selection.readout.predict(test_features)
    metrics = evaluate_predictions(test_data.targets, pred, washout=washout, include_memory_capacity="delayed" in task_name)
    if test_data.metadata.get("target_mode") == "circular":
        metrics["circular_angle_rmse"] = circular_angle_rmse(pred, test_data.metadata["positions"], washout=washout)
    return {
        "task": task_name,
        "topology": topology,
        "epsilon": epsilon,
        "reservoir_dim": model.reservoir_dim,
        "effective_rank": effective_rank(test_features, washout=washout),
        "state_abs_max": float(test_states.abs().max().item()),
        "best_alpha": selection.alpha,
        **metrics,
    }


def run(seed: int = 321) -> list[dict]:
    tasks = [
        (
            "delayed_memory_50",
            generate_delayed_memory(length=620, delay=50, batch_size=3, seed=seed + 1),
            generate_delayed_memory(length=340, delay=50, batch_size=2, seed=seed + 1001),
            70,
        ),
        (
            "quasiperiodic_h10",
            generate_quasiperiodic(length=620, batch_size=3, horizon=10, seed=seed + 2),
            generate_quasiperiodic(length=340, batch_size=2, horizon=10, seed=seed + 1002),
            60,
        ),
        (
            "path_integration_2d",
            generate_path_integration(length=620, batch_size=3, dim=2, seed=seed + 3),
            generate_path_integration(length=340, batch_size=2, dim=2, seed=seed + 1003),
            60,
        ),
    ]
    records = []
    for task_name, train_data, test_data, washout in tasks:
        for topology in COUPLING_TOPOLOGIES:
            for epsilon in COUPLING_STRENGTHS:
                if topology == "none" and epsilon != 0.0:
                    continue
                record = _score_task(task_name, train_data, test_data, washout, seed, topology, epsilon)
                records.append(record)
                print(
                    f"{task_name:20s} {topology:20s} eps={epsilon:<6g} "
                    f"nrmse={record['nrmse']:.4f} max={record['state_abs_max']:.2f}"
                )
    write_json_csv(RESULTS_DIR / "ablation_coupling.json", RESULTS_DIR / "ablation_coupling.csv", records)
    return records


if __name__ == "__main__":
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    run()
