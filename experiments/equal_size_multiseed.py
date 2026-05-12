"""Equal-size, multi-seed reservoir comparisons.

This script does not change any architecture. It instantiates the existing ESN,
oscillatory grid, independent MGRN, coupled MGRN, and MSGMN-v1 models with
approximately matched reservoir dimensions, runs deterministic multi-seed
benchmarks, and saves raw plus aggregate statistics.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics
from typing import Any, Iterable

import torch

from grid_reservoir.data import (
    SequenceDataset,
    generate_delayed_memory,
    generate_mackey_glass,
    generate_narma,
    generate_path_integration,
    generate_quasiperiodic,
)
from grid_reservoir.models import (
    ESNConfig,
    EchoStateNetwork,
    MGRNConfig,
    MSGMNConfig,
    ModularGridReservoir,
    MultiScaleGridMemoryNetwork,
    OscillatoryGridConfig,
    OscillatoryGridReservoir,
)
from mgrn_experiment_lib import benchmark_specs, write_json_csv
from msgmn_experiment_lib import score_msgmn, score_plain_reservoir


RESULTS_DIR = Path("results")
TARGET_DIMS = (128, 256, 512, 1024)
SEEDS = (0, 1, 2, 3, 4, 123, 999)
MODELS = ("esn", "osc_grid", "independent_grid", "mgrn", "msgmn_v1")


def core_benchmark_specs(seed: int) -> list[tuple[str, SequenceDataset, SequenceDataset, int, bool]]:
    """Representative CPU-friendly subset for multi-size, multi-seed runs."""

    return [
        (
            "narma_10",
            generate_narma(order=10, length=420, batch_size=2, seed=seed + 10),
            generate_narma(order=10, length=260, batch_size=1, seed=seed + 1010),
            60,
            False,
        ),
        (
            "delayed_memory_50",
            generate_delayed_memory(length=460, delay=50, batch_size=2, seed=seed + 50),
            generate_delayed_memory(length=280, delay=50, batch_size=1, seed=seed + 1050),
            70,
            True,
        ),
        (
            "quasiperiodic_h10",
            generate_quasiperiodic(length=420, batch_size=2, horizon=10, seed=seed + 10),
            generate_quasiperiodic(length=260, batch_size=1, horizon=10, seed=seed + 1010),
            60,
            False,
        ),
        (
            "path_integration_2d",
            generate_path_integration(length=420, batch_size=2, dim=2, seed=seed + 50, target_mode="circular"),
            generate_path_integration(length=260, batch_size=1, dim=2, seed=seed + 1050, target_mode="circular"),
            60,
            False,
        ),
        (
            "mackey_glass",
            generate_mackey_glass(length=420, batch_size=2, seed=seed + 60),
            generate_mackey_glass(length=260, batch_size=1, seed=seed + 1060),
            60,
            False,
        ),
    ]


def specs_for_suite(suite: str, seed: int) -> list[tuple[str, SequenceDataset, SequenceDataset, int, bool]]:
    if suite == "core":
        return core_benchmark_specs(seed)
    if suite == "full":
        return benchmark_specs(seed)
    raise ValueError(f"unknown suite {suite!r}")


def make_equal_size_esn(input_dim: int, seed: int, target_dim: int) -> EchoStateNetwork:
    return EchoStateNetwork(
        ESNConfig(
            input_dim=input_dim,
            reservoir_size=target_dim,
            spectral_radius=0.9,
            leak_rate=0.35,
            density=0.12,
            input_scale=0.6,
            seed=seed,
        )
    )


def _osc_grid_size(target_dim: int) -> tuple[int, int]:
    oscillators = max(2, target_dim // 8)
    features = max(1, round((target_dim - 5 * oscillators) / 2))
    return oscillators, features


def make_equal_size_osc_grid(input_dim: int, seed: int, target_dim: int) -> OscillatoryGridReservoir:
    oscillators, features = _osc_grid_size(target_dim)
    return OscillatoryGridReservoir(
        OscillatoryGridConfig(
            input_dim=input_dim,
            num_oscillators=oscillators,
            features_per_module=features,
            rho_min=0.7,
            rho_max=0.999,
            omega_min=0.005,
            omega_max=2.5,
            seed=seed,
        )
    )


def _mgrn_size(target_dim: int) -> tuple[int, int, int]:
    modules = 8
    per_module = max(8, round(target_dim / modules))
    oscillators = max(1, round(per_module / 8))
    features = max(1, round((per_module - 5 * oscillators) / 2))
    return modules, oscillators, features


def make_equal_size_mgrn(
    input_dim: int,
    seed: int,
    target_dim: int,
    coupling_strength: float,
    coupling_topology: str,
) -> ModularGridReservoir:
    modules, oscillators, features = _mgrn_size(target_dim)
    base_rhos = (0.7, 0.8, 0.9, 0.95, 0.98, 0.995, 0.992, 0.985)
    rho_values = base_rhos[:oscillators] if oscillators <= len(base_rhos) else None
    return ModularGridReservoir(
        MGRNConfig(
            input_dim=input_dim,
            num_modules=modules,
            oscillators_per_module=oscillators,
            features_per_module=features,
            rho_values=rho_values,
            input_scale=0.8,
            coupling_strength=coupling_strength,
            coupling_topology=coupling_topology,
            coupling_density=0.18,
            include_raw_state=True,
            include_radius=True,
            include_phase=False,
            include_phase_sincos=True,
            include_fourier_features=True,
            seed=seed,
        )
    )


def _msgmn_dim(modules: int, oscillators: int, fourier: int, beats: int, phase_dim: int = 2) -> int:
    per_module = 7 * oscillators + 4 * fourier + 2 * phase_dim
    beat_dim = max(0, modules - 1) * (2 * phase_dim + 2 * beats)
    return modules * per_module + beat_dim


def _msgmn_size(target_dim: int) -> tuple[int, int, int, int]:
    best: tuple[int, int, int, int, int] | None = None
    for modules in range(2, 17):
        for oscillators in range(1, 65):
            for fourier in range(1, 65):
                for beats in range(1, 17):
                    dim = _msgmn_dim(modules, oscillators, fourier, beats)
                    score = (
                        abs(dim - target_dim),
                        abs(modules - 8),
                        abs(beats - max(1, min(8, fourier // 2))),
                        dim,
                    )
                    if best is None or score < best[:4]:
                        best = (*score, modules, oscillators, fourier, beats)
    assert best is not None
    return best[4], best[5], best[6], best[7]


def make_equal_size_msgmn(input_dim: int, seed: int, target_dim: int) -> MultiScaleGridMemoryNetwork:
    modules, oscillators, fourier, beats = _msgmn_size(target_dim)
    rhos = (0.70, 0.80, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999)
    return MultiScaleGridMemoryNetwork(
        MSGMNConfig(
            input_dim=input_dim,
            num_modules=modules,
            oscillators_per_module=oscillators,
            phase_dim=2,
            rho_values=rhos[:modules] if modules <= len(rhos) else None,
            omega_min=0.005,
            omega_max=2.5,
            grid_scales=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
            input_scale=0.8,
            phase_input_scale=0.18,
            fourier_features_per_module=fourier,
            beat_features_per_pair=beats,
            recurrent_coupling=False,
            coupling_epsilon=0.0,
            seed=seed,
        )
    )


def make_reservoir(model: str, input_dim: int, seed: int, target_dim: int) -> object:
    if model == "esn":
        return make_equal_size_esn(input_dim, seed, target_dim)
    if model == "osc_grid":
        return make_equal_size_osc_grid(input_dim, seed, target_dim)
    if model == "independent_grid":
        return make_equal_size_mgrn(input_dim, seed, target_dim, coupling_strength=0.0, coupling_topology="none")
    if model == "mgrn":
        return make_equal_size_mgrn(input_dim, seed, target_dim, coupling_strength=0.03, coupling_topology="adjacent_plus_random")
    if model == "msgmn_v1":
        return make_equal_size_msgmn(input_dim, seed, target_dim)
    raise ValueError(f"unknown model {model!r}")


def config_metadata(model: str, reservoir: object) -> dict[str, Any]:
    cfg = getattr(reservoir, "config")
    out: dict[str, Any] = {}
    for name in (
        "reservoir_size",
        "num_oscillators",
        "num_modules",
        "oscillators_per_module",
        "features_per_module",
        "fourier_features_per_module",
        "beat_features_per_pair",
        "coupling_strength",
        "coupling_topology",
    ):
        if hasattr(cfg, name):
            out[f"cfg_{name}"] = getattr(cfg, name)
    out["model_family"] = model
    return out


def record_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (row["suite"], row["benchmark"], row["target_dim"], row["model"], row["seed"])


def load_existing(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _write_outputs(prefix: str, records: list[dict[str, Any]]) -> None:
    raw_json = RESULTS_DIR / f"{prefix}_raw.json"
    raw_csv = RESULTS_DIR / f"{prefix}_raw.csv"
    summary = summarize(records)
    write_json_csv(raw_json, raw_csv, records)
    write_json_csv(RESULTS_DIR / f"{prefix}_summary.json", RESULTS_DIR / f"{prefix}_summary.csv", summary)


def score_model(
    model_name: str,
    reservoir: object,
    train_data: SequenceDataset,
    test_data: SequenceDataset,
    washout: int,
    seed: int,
    include_memory_capacity: bool,
) -> dict[str, Any]:
    if model_name == "msgmn_v1":
        result = score_msgmn(
            reservoir,  # type: ignore[arg-type]
            train_data,
            test_data,
            washout=washout,
            seed=seed,
            include_memory_capacity=include_memory_capacity,
            sweep_group_weights=True,
        )
        result["model"] = "msgmn_v1"
        return result
    return score_plain_reservoir(
        model_name,
        reservoir,
        train_data,
        test_data,
        washout=washout,
        seed=seed,
        include_memory_capacity=include_memory_capacity,
    )


def run_comparison(
    suite: str,
    target_dims: Iterable[int],
    seeds: Iterable[int],
    models: Iterable[str],
    prefix: str,
    resume: bool,
) -> list[dict[str, Any]]:
    raw_path = RESULTS_DIR / f"{prefix}_raw.json"
    records = load_existing(raw_path) if resume else []
    seen = {record_key(row) for row in records}
    total = 0
    for seed in seeds:
        for benchmark, train_data, test_data, washout, include_mc in specs_for_suite(suite, seed):
            input_dim = train_data.inputs.shape[-1]
            for target_dim in target_dims:
                for model_name in models:
                    key = (suite, benchmark, int(target_dim), model_name, int(seed))
                    if key in seen:
                        continue
                    reservoir = make_reservoir(model_name, input_dim, seed, int(target_dim))
                    result = score_model(model_name, reservoir, train_data, test_data, washout, seed, include_mc)
                    result.update(config_metadata(model_name, reservoir))
                    result["suite"] = suite
                    result["benchmark"] = benchmark
                    result["target_dim"] = int(target_dim)
                    result["size_error"] = int(result["reservoir_dim"]) - int(target_dim)
                    for field in ("delay", "horizon", "target_mode"):
                        if field in train_data.metadata:
                            result[field] = train_data.metadata[field]
                    records.append(result)
                    seen.add(key)
                    total += 1
                    _write_outputs(prefix, records)
                    print(
                        f"{suite:4s} seed={seed:4d} {benchmark:22s} target={target_dim:4d} "
                        f"{model_name:16s} dim={result['reservoir_dim']:4d} "
                        f"nrmse={result['nrmse']:.4f} rank={result.get('effective_rank', float('nan')):.1f}"
                    )
    _write_outputs(prefix, records)
    print(f"Completed {total} new runs; total records={len(records)}")
    return records


def _mean(values: list[float]) -> float:
    return float(statistics.fmean(values)) if values else float("nan")


def _std(values: list[float]) -> float:
    return float(statistics.stdev(values)) if len(values) > 1 else 0.0


def _counter_summary(values: list[Any]) -> tuple[Any, str]:
    clean = [value for value in values if value not in (None, "")]
    if not clean:
        return None, ""
    counts = Counter(str(value) for value in clean)
    mode = counts.most_common(1)[0][0]
    return mode, json.dumps(dict(sorted(counts.items())), sort_keys=True)


def summarize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[(row["suite"], row["benchmark"], row["target_dim"], row["model"])].append(row)
    summary = []
    for (suite, benchmark, target_dim, model), rows in sorted(grouped.items()):
        numeric_fields = ("nrmse", "train_time_sec", "effective_rank", "reservoir_dim", "val_nrmse")
        out: dict[str, Any] = {
            "suite": suite,
            "benchmark": benchmark,
            "target_dim": target_dim,
            "model": model,
            "n": len(rows),
            "seeds": " ".join(str(row["seed"]) for row in sorted(rows, key=lambda item: item["seed"])),
        }
        for field in numeric_fields:
            values = [float(row[field]) for row in rows if row.get(field) not in (None, "")]
            out[f"{field}_mean"] = _mean(values)
            out[f"{field}_std"] = _std(values)
        for field in ("best_alpha", "selected_osc_weight", "selected_phase_weight", "selected_beat_weight"):
            mode, counts = _counter_summary([row.get(field) for row in rows])
            out[f"{field}_mode"] = mode
            out[f"{field}_counts"] = counts
        summary.append(out)
    return summary


def _parse_ints(values: list[str] | None, default: tuple[int, ...]) -> tuple[int, ...]:
    if not values:
        return default
    return tuple(int(value) for value in values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("core", "full"), default="core")
    parser.add_argument("--dims", nargs="*", default=None, help="Target reservoir dimensions.")
    parser.add_argument("--seeds", nargs="*", default=None, help="Random seeds.")
    parser.add_argument("--models", nargs="*", default=None, choices=MODELS)
    parser.add_argument("--prefix", default="equal_size_multiseed")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing raw results for this prefix.")
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    run_comparison(
        suite=args.suite,
        target_dims=_parse_ints(args.dims, TARGET_DIMS),
        seeds=_parse_ints(args.seeds, SEEDS),
        models=tuple(args.models) if args.models else MODELS,
        prefix=args.prefix,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
