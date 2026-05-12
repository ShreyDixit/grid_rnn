"""Run explicit memory probe curves for ESN, independent grid modules, MGRN, and hybrid."""

from __future__ import annotations

import torch

from grid_reservoir.data import generate_delayed_memory
from grid_reservoir.utils.config import MEMORY_DELAYS
from mgrn_experiment_lib import RESULTS_DIR, make_model_states, score_state_blocks, write_json_csv


def run(seed: int = 654) -> list[dict]:
    records = []
    for delay in MEMORY_DELAYS:
        train = generate_delayed_memory(length=760, delay=delay, batch_size=3, seed=seed + delay)
        test = generate_delayed_memory(length=420, delay=delay, batch_size=2, seed=seed + 1000 + delay)
        washout = min(delay + 20, 260)
        states = make_model_states(train, test, seed=seed)
        for model_name, (train_blocks, test_blocks, use_gamma, reservoir_dim) in states.items():
            record = score_state_blocks(
                model_name,
                train_blocks,
                test_blocks,
                train,
                test,
                washout,
                reservoir_dim,
                seed,
                include_memory_capacity=True,
                use_gamma=use_gamma,
            )
            record["delay"] = delay
            records.append(record)
            print(f"delay={delay:<3d} {model_name:18s} capacity={record['memory_capacity']:.4f}")
    write_json_csv(RESULTS_DIR / "memory_probe.json", RESULTS_DIR / "memory_probe.csv", records)
    return records


if __name__ == "__main__":
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    run()
