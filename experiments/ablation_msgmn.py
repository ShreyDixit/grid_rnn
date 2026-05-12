"""Ablations for the Multi-Scale Grid Memory Network."""

from __future__ import annotations

import torch

from grid_reservoir.data import generate_delayed_memory, generate_path_integration, generate_quasiperiodic
from msgmn_experiment_lib import RESULTS_DIR, make_msgmn, score_msgmn, write_json_csv


def _tasks(seed: int):
    return [
        (
            "delayed_memory_50",
            generate_delayed_memory(length=560, delay=50, batch_size=3, seed=seed + 1),
            generate_delayed_memory(length=320, delay=50, batch_size=2, seed=seed + 1001),
            70,
            True,
        ),
        (
            "quasiperiodic_h10",
            generate_quasiperiodic(length=560, batch_size=3, horizon=10, seed=seed + 2),
            generate_quasiperiodic(length=320, batch_size=2, horizon=10, seed=seed + 1002),
            60,
            False,
        ),
        (
            "path_integration_2d",
            generate_path_integration(length=560, batch_size=3, dim=2, seed=seed + 3),
            generate_path_integration(length=320, batch_size=2, dim=2, seed=seed + 1003),
            60,
            False,
        ),
    ]


def _record(
    task: str,
    label: str,
    model,
    train,
    test,
    washout: int,
    seed: int,
    include_mc: bool,
    group_weights: dict[str, float] | None = None,
    **extra,
) -> dict:
    result = score_msgmn(
        model,
        train,
        test,
        washout=washout,
        seed=seed,
        include_memory_capacity=include_mc,
        sweep_group_weights=False,
        group_weights=group_weights,
    )
    result["task"] = task
    result.update(extra)
    if "variant" not in result:
        result["variant"] = label
    print(f"{task:20s} {label:24s} nrmse={result['nrmse']:.4f}")
    return result


def run(seed: int = 777) -> list[dict]:
    records: list[dict] = []
    feature_variants = {
        "full": {},
        "no_persistent_phase": {
            "include_phase_sincos": False,
            "include_phase_fourier": False,
            "include_cross_scale_beats": False,
        },
        "no_damped_osc": {
            "include_raw_osc": False,
            "include_radius": False,
            "include_osc_sincos": False,
            "include_osc_fourier": False,
        },
        "no_fourier": {"include_fourier_features": False},
        "no_beat": {"include_cross_scale_beats": False},
    }
    for task, train, test, washout, include_mc in _tasks(seed):
        input_dim = train.inputs.shape[-1]
        for variant, kwargs in feature_variants.items():
            model = make_msgmn(input_dim, seed=seed, num_modules=6, oscillators_per_module=8, **kwargs)
            records.append(_record(task, variant, model, train, test, washout, seed, include_mc, variant=variant))
        for beat_weight in (0.0, 0.03, 0.1, 0.3, 1.0):
            model = make_msgmn(input_dim, seed=seed + 10)
            records.append(
                _record(
                    task,
                    f"beat_weight_{beat_weight}",
                    model,
                    train,
                    test,
                    washout,
                    seed,
                    include_mc,
                    group_weights={"beat": beat_weight},
                    beat_weight=beat_weight,
                    variant="beat_weight",
                )
            )
        for phase_scale in (0.05, 0.1, 0.18, 0.3):
            model = make_msgmn(input_dim, seed=seed + 20, phase_input_scale=phase_scale)
            records.append(
                _record(
                    task,
                    f"phase_scale_{phase_scale}",
                    model,
                    train,
                    test,
                    washout,
                    seed,
                    include_mc,
                    phase_scale=phase_scale,
                    variant="phase_scale",
                )
            )
        for epsilon in (0.0, 0.0001, 0.0003, 0.001, 0.003, 0.01):
            model = make_msgmn(
                input_dim,
                seed=seed + 30,
                recurrent_coupling=epsilon > 0.0,
                coupling_epsilon=epsilon,
            )
            records.append(
                _record(
                    task,
                    f"epsilon_{epsilon}",
                    model,
                    train,
                    test,
                    washout,
                    seed,
                    include_mc,
                    coupling_epsilon=epsilon,
                    variant="coupling_epsilon",
                )
            )
        for modules in (4, 8, 16):
            model = make_msgmn(input_dim, seed=seed + 40, num_modules=modules, oscillators_per_module=6)
            records.append(
                _record(
                    task,
                    f"modules_{modules}",
                    model,
                    train,
                    test,
                    washout,
                    seed,
                    include_mc,
                    num_modules=modules,
                    variant="num_modules",
                )
            )
        for label, modules, osc, fourier in (("dim_128", 4, 4, 4), ("dim_256", 6, 6, 6), ("dim_512", 8, 8, 8)):
            model = make_msgmn(input_dim, seed=seed + 50, num_modules=modules, oscillators_per_module=osc, fourier_features_per_module=fourier)
            records.append(
                _record(
                    task,
                    label,
                    model,
                    train,
                    test,
                    washout,
                    seed,
                    include_mc,
                    dimension_setting=label,
                    variant="dimension",
                )
            )
    write_json_csv(RESULTS_DIR / "msgmn_ablation.json", RESULTS_DIR / "msgmn_ablation.csv", records)
    return records


if __name__ == "__main__":
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    run()
