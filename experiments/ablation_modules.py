"""Ablate MGRN number of modules and module size."""

from __future__ import annotations

import torch

from grid_reservoir.data import generate_quasiperiodic
from grid_reservoir.training import evaluate_predictions, select_readout
from grid_reservoir.utils.config import RIDGE_ALPHAS
from mgrn_experiment_lib import RESULTS_DIR, make_mgrn, write_json_csv


def run(seed: int = 456) -> list[dict]:
    train = generate_quasiperiodic(length=640, batch_size=3, horizon=10, seed=seed)
    test = generate_quasiperiodic(length=360, batch_size=2, horizon=10, seed=seed + 1000)
    records = []
    for modules in (2, 4, 8, 16):
        for size in (4, 8, 16, 32):
            model = make_mgrn(
                input_dim=1,
                seed=seed + modules + size,
                coupling_strength=0.03,
                coupling_topology="adjacent_plus_random",
                num_modules=modules,
                oscillators_per_module=size,
                features_per_module=8,
            )
            train_states = model.forward(train.inputs)
            test_states = model.forward(test.inputs)
            selection = select_readout([train_states], train.targets, washout=60, alphas=RIDGE_ALPHAS)
            pred = selection.readout.predict(selection.transform([test_states]))
            metrics = evaluate_predictions(test.targets, pred, washout=60)
            record = {
                "num_modules": modules,
                "oscillators_per_module": size,
                "reservoir_dim": model.reservoir_dim,
                "best_alpha": selection.alpha,
                **metrics,
            }
            records.append(record)
            print(f"modules={modules:<2d} size={size:<2d} nrmse={record['nrmse']:.4f}")
    write_json_csv(RESULTS_DIR / "ablation_modules.json", RESULTS_DIR / "ablation_modules.csv", records)
    return records


if __name__ == "__main__":
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    run()
