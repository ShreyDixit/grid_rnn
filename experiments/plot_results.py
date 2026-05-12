"""Plot MSGMN benchmark and ablation results."""

from __future__ import annotations

from msgmn_plot_results import main


if __name__ == "__main__":
    main()
    raise SystemExit

'''Legacy plot code below is bypassed by the MSGMN entrypoint.

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
FIGURE_DIR = RESULTS_DIR / "figures"


def _load_rows() -> list[dict[str, str]]:
    path = RESULTS_DIR / "results.csv"
    if not path.exists():
        raise FileNotFoundError("results/results.csv not found. Run experiments/run_benchmarks.py first.")
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _to_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else float("nan")


def plot_benchmark_performance(rows: list[dict[str, str]]) -> None:
    labels = sorted({row["benchmark"] for row in rows})
    models = sorted({row["model"] for row in rows})
    x = range(len(labels))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(12, 5))
    for idx, model in enumerate(models):
        values = []
        for label in labels:
            match = next(row for row in rows if row["benchmark"] == label and row["model"] == model)
            values.append(_to_float(match, "nrmse"))
        offsets = [pos + idx * width for pos in x]
        ax.bar(offsets, values, width=width, label=model)
    ax.set_ylabel("NRMSE")
    ax.set_title("Benchmark performance")
    ax.set_xticks([pos + width * (len(models) - 1) / 2 for pos in x])
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "benchmark_nrmse.png", dpi=160)
    plt.close(fig)


def plot_memory_vs_delay(rows: list[dict[str, str]]) -> None:
    memory_rows = [row for row in rows if row["benchmark"].startswith("delayed_memory")]
    if not memory_rows:
        return
    by_model: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for row in memory_rows:
        by_model[row["model"]].append((int(float(row["delay"])), _to_float(row, "nrmse")))
    fig, ax = plt.subplots(figsize=(7, 4))
    for model, values in sorted(by_model.items()):
        values = sorted(values)
        ax.plot([v[0] for v in values], [v[1] for v in values], marker="o", label=model)
    ax.set_xlabel("Delay")
    ax.set_ylabel("NRMSE")
    ax.set_title("Delayed memory vs horizon")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "memory_vs_delay.png", dpi=160)
    plt.close(fig)


def plot_size_vs_error(rows: list[dict[str, str]]) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    models = sorted({row["model"] for row in rows})
    for model in models:
        subset = [row for row in rows if row["model"] == model]
        ax.scatter(
            [_to_float(row, "reservoir_dim") for row in subset],
            [_to_float(row, "nrmse") for row in subset],
            label=model,
            alpha=0.75,
        )
    ax.set_xlabel("Reservoir dimension")
    ax.set_ylabel("NRMSE")
    ax.set_title("Model size vs error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "size_vs_error.png", dpi=160)
    plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    rows = _load_rows()
    plot_benchmark_performance(rows)
    plot_memory_vs_delay(rows)
    plot_size_vs_error(rows)
    print(f"Saved figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
'''
