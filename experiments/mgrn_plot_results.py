"""Plot MGRN benchmark and ablation results."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
FIGURE_DIR = RESULTS_DIR / "figures"
MODEL_ORDER = ("esn", "independent_grid", "mgrn", "esn_plus_mgrn")


def _load_csv(name: str) -> list[dict[str, str]]:
    path = RESULTS_DIR / name
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else float("nan")


def plot_benchmarks(rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    labels = sorted({row["benchmark"] for row in rows})
    width = 0.82 / len(MODEL_ORDER)
    fig, ax = plt.subplots(figsize=(15, 5.5))
    for idx, model in enumerate(MODEL_ORDER):
        values = []
        for label in labels:
            match = next(row for row in rows if row["benchmark"] == label and row["model"] == model)
            values.append(_float(match, "nrmse"))
        ax.bar([x + idx * width for x in range(len(labels))], values, width=width, label=model, alpha=0.82)
    ax.set_ylabel("NRMSE")
    ax.set_title("MGRN benchmark performance")
    ax.set_xticks([x + width * (len(MODEL_ORDER) - 1) / 2 for x in range(len(labels))])
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.legend(ncols=2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "benchmark_nrmse.png", dpi=160)
    plt.close(fig)


def plot_memory(rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for row in rows:
        grouped[row["model"]].append((int(float(row["delay"])), _float(row, "memory_capacity")))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model in MODEL_ORDER:
        vals = sorted(grouped.get(model, []))
        if vals:
            ax.plot([v[0] for v in vals], [v[1] for v in vals], marker="o", linewidth=2, alpha=0.78, label=model)
    ax.set_xscale("log")
    ax.set_xlabel("Delay")
    ax.set_ylabel("Memory capacity")
    ax.set_title("Delay memory probe")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "memory_probe.png", dpi=160)
    fig.savefig(FIGURE_DIR / "memory_vs_delay.png", dpi=160)
    plt.close(fig)


def plot_size_vs_error(rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model in MODEL_ORDER:
        subset = [row for row in rows if row["model"] == model]
        if subset:
            ax.scatter(
                [_float(row, "reservoir_dim") for row in subset],
                [_float(row, "nrmse") for row in subset],
                alpha=0.75,
                label=model,
            )
    ax.set_xlabel("Reservoir dimension")
    ax.set_ylabel("NRMSE")
    ax.set_title("Model size vs error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "size_vs_error.png", dpi=160)
    plt.close(fig)


def plot_coupling(rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    for task in sorted({row["task"] for row in rows}):
        fig, ax = plt.subplots(figsize=(8, 5))
        for topology in sorted({row["topology"] for row in rows}):
            vals = sorted(
                [(_float(row, "epsilon"), _float(row, "nrmse")) for row in rows if row["task"] == task and row["topology"] == topology]
            )
            if vals:
                ax.plot([v[0] for v in vals], [v[1] for v in vals], marker="o", alpha=0.75, label=topology)
        ax.set_xscale("symlog", linthresh=0.001)
        ax.set_xlabel("Coupling strength epsilon")
        ax.set_ylabel("NRMSE")
        ax.set_title(f"Coupling ablation: {task}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / f"coupling_{task}.png", dpi=160)
        plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for png in FIGURE_DIR.glob("*.png"):
        png.unlink()
    benchmark_rows = _load_csv("results.csv")
    plot_benchmarks(benchmark_rows)
    plot_size_vs_error(benchmark_rows)
    plot_memory(_load_csv("memory_probe.csv"))
    plot_coupling(_load_csv("ablation_coupling.csv"))
    print(f"Saved figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
