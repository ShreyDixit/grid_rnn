"""Executable MGRN benchmark suite."""

from __future__ import annotations

import torch

from mgrn_experiment_lib import run_benchmark_suite


def main() -> None:
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    run_benchmark_suite(seed=123)


if __name__ == "__main__":
    main()
