"""Plot MSGMN benchmark and ablation results."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
FIGURE_DIR = RESULTS_DIR / "figures"
MODEL_ORDER = ("esn", "osc_grid", "independent_grid", "mgrn", "msgmn")


def _load_csv(name: str) -> list[dict[str, str]]:
    path = RESULTS_DIR / name
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else float("nan")


def plot_benchmark_bars(rows: list[dict[str, str]]) -> None:
    rows = [row for row in rows if row["model"] in MODEL_ORDER]
    labels = sorted({row["benchmark"] for row in rows})
    if not labels:
        return
    width = 0.84 / len(MODEL_ORDER)
    fig, ax = plt.subplots(figsize=(16, 5.5))
    for idx, model in enumerate(MODEL_ORDER):
        values = []
        for label in labels:
            match = next((row for row in rows if row["benchmark"] == label and row["model"] == model), None)
            values.append(float("nan") if match is None else _float(match, "nrmse"))
        ax.bar([x + idx * width for x in range(len(labels))], values, width=width, alpha=0.82, label=model)
    ax.set_ylabel("NRMSE")
    ax.set_title("MSGMN vs reference reservoirs")
    ax.set_xticks([x + width * (len(MODEL_ORDER) - 1) / 2 for x in range(len(labels))])
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.legend(ncols=3)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "msgmn_benchmark_nrmse.png", dpi=160)
    plt.close(fig)


def plot_memory(rows: list[dict[str, str]]) -> None:
    memory_rows = [row for row in rows if row.get("delay") and row["model"] in MODEL_ORDER]
    if not memory_rows:
        return
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for row in memory_rows:
        grouped[row["model"]].append((int(float(row["delay"])), _float(row, "memory_capacity")))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for model in MODEL_ORDER:
        vals = sorted(grouped.get(model, []))
        if vals:
            ax.plot([v[0] for v in vals], [v[1] for v in vals], marker="o", alpha=0.78, linewidth=2, label=model)
    ax.set_xscale("log")
    ax.set_xlabel("Delay")
    ax.set_ylabel("Memory capacity")
    ax.set_title("MSGMN memory probe")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "msgmn_memory_capacity.png", dpi=160)
    plt.close(fig)


def plot_quasiperiodic_horizon(rows: list[dict[str, str]]) -> None:
    qrows = [row for row in rows if row["benchmark"].startswith("quasiperiodic") and row["model"] in MODEL_ORDER]
    if not qrows:
        return
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for row in qrows:
        grouped[row["model"]].append((int(float(row["horizon"])), _float(row, "nrmse")))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for model in MODEL_ORDER:
        vals = sorted(grouped.get(model, []))
        if vals:
            ax.plot([v[0] for v in vals], [v[1] for v in vals], marker="o", linewidth=2, alpha=0.78, label=model)
    ax.set_xscale("log")
    ax.set_xlabel("Prediction horizon")
    ax.set_ylabel("NRMSE")
    ax.set_title("Quasiperiodic prediction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "msgmn_quasiperiodic_horizon.png", dpi=160)
    plt.close(fig)


def plot_path_error(rows: list[dict[str, str]]) -> None:
    prows = [row for row in rows if row["benchmark"] == "path_integration_2d"]
    if not prows:
        return
    labels = [row["model"] for row in prows]
    values = [_float(row, "circular_angle_rmse") for row in prows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(range(len(labels)), values, alpha=0.82)
    ax.set_ylabel("Circular angle RMSE")
    ax.set_title("Path integration angular error")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "msgmn_path_error.png", dpi=160)
    plt.close(fig)


def plot_ablation(rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    for key, filename, title in (
        ("beat_weight", "msgmn_beat_weight.png", "Beat weight ablation"),
        ("coupling_epsilon", "msgmn_coupling_epsilon.png", "Coupling epsilon ablation"),
        ("variant", "msgmn_feature_ablation.png", "Feature group ablation"),
    ):
        subset = [row for row in rows if row.get(key) not in ("", None)]
        if not subset:
            continue
        fig, ax = plt.subplots(figsize=(8, 4.5))
        if key == "variant":
            labels = [row[key] for row in subset]
            vals = [_float(row, "nrmse") for row in subset]
            ax.bar(range(len(labels)), vals, alpha=0.82)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=25, ha="right")
        else:
            grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for row in subset:
                grouped[row["task"]].append((_float(row, key), _float(row, "nrmse")))
            for task, vals in sorted(grouped.items()):
                vals = sorted(vals)
                ax.plot([v[0] for v in vals], [v[1] for v in vals], marker="o", label=task)
            ax.legend()
            ax.set_xscale("symlog", linthresh=0.001)
        ax.set_ylabel("NRMSE")
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / filename, dpi=160)
        plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    rows = _load_csv("msgmn_results.csv")
    ablation = _load_csv("msgmn_ablation.csv")
    plot_benchmark_bars(rows)
    plot_memory(rows)
    plot_quasiperiodic_horizon(rows)
    plot_path_error(rows)
    plot_ablation(ablation)
    print(f"Saved MSGMN figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
