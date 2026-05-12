"""Run MSGMN benchmarks against reference reservoirs."""

from __future__ import annotations

import torch

from msgmn_experiment_lib import run_msgmn_benchmark_suite


def main() -> None:
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    run_msgmn_benchmark_suite(seed=123, small=False)


if __name__ == "__main__":
    main()
