from __future__ import annotations

import torch

from grid_rnn.data import (
    generate_delayed_memory,
    generate_mackey_glass,
    generate_narma,
    generate_path_integration,
    generate_quasiperiodic,
)
from grid_reservoir.data import (
    generate_delayed_memory as generate_mgrn_delayed_memory,
    generate_mackey_glass as generate_mgrn_mackey_glass,
    generate_narma as generate_mgrn_narma,
    generate_path_integration as generate_mgrn_path_integration,
    generate_quasiperiodic as generate_mgrn_quasiperiodic,
)


def test_narma_shapes_and_finiteness() -> None:
    data = generate_narma(order=10, length=80, batch_size=2, seed=31)
    long_data = generate_narma(order=30, length=120, batch_size=2, seed=36)

    assert data.inputs.shape == (2, 80, 1)
    assert data.targets.shape == (2, 80, 1)
    assert torch.isfinite(data.targets).all()
    assert torch.isfinite(long_data.targets).all()


def test_delayed_memory_target() -> None:
    data = generate_delayed_memory(length=30, delay=5, batch_size=1, input_dim=2, seed=32)

    assert torch.allclose(data.targets[:, 5:, :], data.inputs[:, :-5, :])
    assert torch.all(data.targets[:, :5, :] == 0.0)


def test_periodic_and_chaotic_dataset_shapes() -> None:
    quasi = generate_quasiperiodic(length=50, batch_size=3, horizon=4, seed=33)
    path = generate_path_integration(length=50, batch_size=3, dim=2, seed=34)
    raw_path = generate_path_integration(length=50, batch_size=3, dim=2, seed=34, target_mode="raw")
    mackey = generate_mackey_glass(length=50, batch_size=3, seed=35)

    assert quasi.inputs.shape == quasi.targets.shape == (3, 50, 1)
    assert path.inputs.shape == (3, 50, 2)
    assert path.targets.shape == (3, 50, 4)
    assert raw_path.targets.shape == (3, 50, 2)
    assert mackey.inputs.shape == mackey.targets.shape == (3, 50, 1)
    assert torch.isfinite(path.targets).all()


def test_mgrn_dataset_shapes() -> None:
    narma = generate_mgrn_narma(order=10, length=80, batch_size=2, seed=41)
    memory = generate_mgrn_delayed_memory(length=40, delay=7, batch_size=2, input_dim=2, seed=42)
    quasi = generate_mgrn_quasiperiodic(length=50, batch_size=2, horizon=10, seed=43)
    path = generate_mgrn_path_integration(length=50, batch_size=2, dim=2, seed=44)
    mackey = generate_mgrn_mackey_glass(length=50, batch_size=2, seed=45)

    assert narma.inputs.shape == narma.targets.shape == (2, 80, 1)
    assert memory.inputs.shape == memory.targets.shape == (2, 40, 2)
    assert quasi.inputs.shape == quasi.targets.shape == (2, 50, 1)
    assert path.inputs.shape == (2, 50, 2)
    assert path.targets.shape == (2, 50, 4)
    assert mackey.inputs.shape == mackey.targets.shape == (2, 50, 1)
