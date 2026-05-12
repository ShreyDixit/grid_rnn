"""Plot v2 benchmark, memory, selection, and path-integration diagnostics."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
FIGURE_DIR = RESULTS_DIR / "figures_v2"
DISPLAY_MODELS = ("esn", "osc_grid", "esn_plus_osc_grid")
MODEL_STYLE = {
    "esn": {"color": "tab:blue", "marker": "o", "linestyle": "-"},
    "osc_grid": {"color": "tab:green", "marker": "s", "linestyle": "--"},
    "esn_plus_osc_grid": {"color": "tab:orange", "marker": "^", "linestyle": "-."},
}


def _load_csv(name: str) -> list[dict[str, str]]:
    path = RESULTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run experiments/run_benchmarks_v2.py first.")
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _to_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else float("nan")


def _model_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [row for row in rows if row["model"] in DISPLAY_MODELS]


def _clear_stale_figures() -> None:
    for path in FIGURE_DIR.glob("*.png"):
        path.unlink()


def plot_benchmark_bars(rows: list[dict[str, str]]) -> None:
    rows = _model_rows(rows)
    labels = sorted({row["benchmark"] for row in rows})
    models = [model for model in DISPLAY_MODELS if any(row["model"] == model for row in rows)]
    width = 0.82 / len(models)
    fig, ax = plt.subplots(figsize=(14, 5.5))
    for idx, model in enumerate(models):
        values = []
        for label in labels:
            match = next(row for row in rows if row["benchmark"] == label and row["model"] == model)
            values.append(_to_float(match, "nrmse"))
        offsets = [pos + idx * width for pos in range(len(labels))]
        style = MODEL_STYLE.get(model, {})
        ax.bar(
            offsets,
            values,
            width=width,
            label=model,
            alpha=0.82,
            color=style.get("color"),
            edgecolor="black",
            linewidth=0.4,
        )
    ax.set_ylabel("NRMSE")
    ax.set_title("V2 benchmark performance")
    ax.set_xticks([pos + width * (len(models) - 1) / 2 for pos in range(len(labels))])
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.legend(ncols=2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "benchmark_nrmse_v2.png", dpi=160)
    plt.close(fig)


def plot_memory_capacity(rows: list[dict[str, str]]) -> None:
    rows = _model_rows(rows)
    by_model: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for row in rows:
        delay = int(row["delay"])
        by_model[row["model"]].append((delay, _to_float(row, "memory_capacity")))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for model in DISPLAY_MODELS:
        if model not in by_model:
            continue
        values = by_model[model]
        values = sorted(values)
        style = MODEL_STYLE.get(model, {})
        ax.plot(
            [v[0] for v in values],
            [v[1] for v in values],
            label=model,
            alpha=0.78,
            linewidth=2.0,
            markersize=6,
            marker=style.get("marker", "o"),
            linestyle=style.get("linestyle", "-"),
            color=style.get("color"),
        )
    ax.set_xscale("log")
    ax.set_xlabel("Delay")
    ax.set_ylabel("Squared correlation")
    ax.set_title("Memory probe capacity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "memory_capacity_v2.png", dpi=160)
    plt.close(fig)


def plot_gamma_ablation(rows: list[dict[str, str]]) -> None:
    hybrid_rows = [
        row for row in rows if row["model"] in DISPLAY_MODELS and row["gamma"] not in ("", "nan")
    ]
    if not hybrid_rows:
        return
    grouped: dict[tuple[str, str], dict[float, float]] = defaultdict(dict)
    for row in hybrid_rows:
        key = (row["benchmark"], row["model"])
        gamma = _to_float(row, "gamma")
        score = _to_float(row, "val_nrmse")
        grouped[key][gamma] = min(score, grouped[key].get(gamma, float("inf")))
    for benchmark in sorted({key[0] for key in grouped}):
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for (bench, model), values in sorted(grouped.items()):
            if bench != benchmark:
                continue
            xs = sorted(values)
            style = MODEL_STYLE.get(model, {})
            ax.plot(
                xs,
                [values[x] for x in xs],
                label=model,
                alpha=0.78,
                linewidth=2.0,
                markersize=6,
                marker=style.get("marker", "o"),
                linestyle=style.get("linestyle", "-"),
                color=style.get("color"),
            )
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xlabel("gamma")
        ax.set_ylabel("Best validation NRMSE")
        ax.set_title(f"Gamma ablation: {benchmark}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / f"gamma_{benchmark}.png", dpi=160)
        plt.close(fig)


def plot_alpha_ablation(rows: list[dict[str, str]]) -> None:
    rows = _model_rows(rows)
    grouped: dict[tuple[str, str], dict[float, float]] = defaultdict(dict)
    for row in rows:
        key = (row["benchmark"], row["model"])
        alpha = _to_float(row, "alpha")
        score = _to_float(row, "val_nrmse")
        grouped[key][alpha] = min(score, grouped[key].get(alpha, float("inf")))
    for benchmark in sorted({key[0] for key in grouped if not key[0].startswith("memory_probe")}):
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for model in DISPLAY_MODELS:
            values = grouped.get((benchmark, model))
            if values is None:
                continue
            bench = benchmark
            if bench != benchmark:
                continue
            xs = sorted(values)
            style = MODEL_STYLE.get(model, {})
            ax.plot(
                xs,
                [values[x] for x in xs],
                label=model,
                alpha=0.78,
                linewidth=2.0,
                markersize=6,
                marker=style.get("marker", "o"),
                linestyle=style.get("linestyle", "-"),
                color=style.get("color"),
            )
        ax.set_xscale("log")
        ax.set_xlabel("ridge alpha")
        ax.set_ylabel("Best validation NRMSE")
        ax.set_title(f"Ridge alpha ablation: {benchmark}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / f"alpha_{benchmark}.png", dpi=160)
        plt.close(fig)


def plot_path_trajectories() -> None:
    path = RESULTS_DIR / "path_trajectories_v2.json"
    if not path.exists():
        return
    records = json.loads(path.read_text(encoding="utf-8"))
    for record in records:
        if record["model"] not in DISPLAY_MODELS:
            continue
        target = record["target"]
        prediction = record["prediction"]
        if not target:
            continue
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot([p[0] for p in target], [p[1] for p in target], label="target", linewidth=2)
        ax.plot([p[0] for p in prediction], [p[1] for p in prediction], label="prediction", alpha=0.8)
        ax.set_xlabel("x angle")
        ax.set_ylabel("y angle")
        ax.set_title(f"Path trajectory: {record['model']}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / f"path_trajectory_{record['model']}.png", dpi=160)
        plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    _clear_stale_figures()
    benchmark_rows = _load_csv("results_v2.csv")
    selection_rows = _load_csv("selection_v2.csv")
    memory_rows = _load_csv("memory_probe_v2.csv")
    plot_benchmark_bars(benchmark_rows)
    plot_memory_capacity(memory_rows)
    plot_gamma_ablation(selection_rows)
    plot_alpha_ablation(selection_rows)
    plot_path_trajectories()
    print(f"Saved v2 figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
