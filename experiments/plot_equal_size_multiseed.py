"""Plot equal-size multi-seed comparison summaries."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS_DIR = Path("results")
FIGURE_DIR = RESULTS_DIR / "figures"
SUMMARY_PATH = RESULTS_DIR / "equal_size_multiseed_summary.csv"

MODEL_ORDER = ("esn", "osc_grid", "independent_grid", "mgrn", "msgmn_v1")
MODEL_LABELS = {
    "esn": "ESN",
    "osc_grid": "OscGrid",
    "independent_grid": "IndGrid",
    "mgrn": "MGRN",
    "msgmn_v1": "MSGMN-v1",
}
COLORS = {
    "esn": "#4c78a8",
    "osc_grid": "#f58518",
    "independent_grid": "#54a24b",
    "mgrn": "#b279a2",
    "msgmn_v1": "#e45756",
}
MARKERS = {
    "esn": "o",
    "osc_grid": "s",
    "independent_grid": "^",
    "mgrn": "D",
    "msgmn_v1": "P",
}


def _load_rows() -> list[dict[str, str]]:
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"{SUMMARY_PATH} not found. Run experiments/equal_size_multiseed.py first.")
    with SUMMARY_PATH.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _to_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else float("nan")


def plot_nrmse_summary(rows: list[dict[str, str]]) -> Path:
    benchmarks = sorted({row["benchmark"] for row in rows})
    preferred = ["narma_10", "delayed_memory_50", "quasiperiodic_h10", "path_integration_2d", "mackey_glass"]
    benchmarks = [name for name in preferred if name in benchmarks] + [name for name in benchmarks if name not in preferred]

    cols = 3
    rows_n = (len(benchmarks) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(14, 4.3 * rows_n), squeeze=False)
    for ax, benchmark in zip(axes.flat, benchmarks, strict=False):
        subset = [row for row in rows if row["benchmark"] == benchmark]
        for model in MODEL_ORDER:
            series = sorted([row for row in subset if row["model"] == model], key=lambda row: int(row["target_dim"]))
            if not series:
                continue
            xs = [int(row["target_dim"]) for row in series]
            ys = [_to_float(row, "nrmse_mean") for row in series]
            yerr = [_to_float(row, "nrmse_std") for row in series]
            ax.errorbar(
                xs,
                ys,
                yerr=yerr,
                label=MODEL_LABELS[model],
                color=COLORS[model],
                marker=MARKERS[model],
                linewidth=1.8,
                alpha=0.82,
                capsize=3,
            )
        ax.set_title(benchmark)
        ax.set_xlabel("Target reservoir dimension")
        ax.set_ylabel("NRMSE mean +/- std")
        ax.set_xscale("log", base=2)
        ax.set_xticks([128, 256, 512, 1024])
        ax.set_xticklabels(["128", "256", "512", "1024"])
        ax.grid(True, alpha=0.25)
    for ax in axes.flat[len(benchmarks) :]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(MODEL_ORDER), frameon=False)
    fig.suptitle("Equal-Size Multi-Seed Comparison", y=0.98)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / "equal_size_multiseed_nrmse.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def plot_rank_time(rows: list[dict[str, str]]) -> Path:
    dims = sorted({int(row["target_dim"]) for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for model in MODEL_ORDER:
        series = []
        for dim in dims:
            matching = [row for row in rows if row["model"] == model and int(row["target_dim"]) == dim]
            if matching:
                rank = sum(_to_float(row, "effective_rank_mean") for row in matching) / len(matching)
                time = sum(_to_float(row, "train_time_sec_mean") for row in matching) / len(matching)
                series.append((dim, rank, time))
        if not series:
            continue
        xs = [item[0] for item in series]
        axes[0].plot(
            xs,
            [item[1] for item in series],
            color=COLORS[model],
            marker=MARKERS[model],
            label=MODEL_LABELS[model],
            alpha=0.82,
        )
        axes[1].plot(
            xs,
            [item[2] for item in series],
            color=COLORS[model],
            marker=MARKERS[model],
            label=MODEL_LABELS[model],
            alpha=0.82,
        )
    axes[0].set_title("Mean Effective Rank")
    axes[1].set_title("Mean Readout Selection Time")
    for ax in axes:
        ax.set_xlabel("Target reservoir dimension")
        ax.set_xscale("log", base=2)
        ax.set_xticks(dims)
        ax.set_xticklabels([str(dim) for dim in dims])
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Effective rank")
    axes[1].set_ylabel("Seconds")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    path = FIGURE_DIR / "equal_size_multiseed_rank_time.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def main() -> None:
    rows = _load_rows()
    nrmse = plot_nrmse_summary(rows)
    rank_time = plot_rank_time(rows)
    print(f"Saved {nrmse}")
    print(f"Saved {rank_time}")


if __name__ == "__main__":
    main()
