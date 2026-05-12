from __future__ import annotations

import torch

from grid_rnn.models import OscillatoryGridConfig, OscillatoryGridReservoir
from grid_reservoir.models import (
    OscillatoryGridConfig as MGRNOscillatoryGridConfig,
    OscillatoryGridReservoir as MGRNOscillatoryGridReservoir,
)


def test_oscillatory_grid_shapes() -> None:
    x = torch.randn(3, 15, 2)
    model = OscillatoryGridReservoir(
        OscillatoryGridConfig(input_dim=2, num_modules=4, features_per_module=5, seed=41)
    )

    states = model(x)

    assert states.shape == (3, 15, model.reservoir_dim)
    assert model.reservoir_dim == 4 * (2 + 1 + 2 * 5)


def test_oscillatory_grid_rho_stability() -> None:
    model = OscillatoryGridReservoir(
        OscillatoryGridConfig(
            input_dim=1,
            num_modules=2,
            rho_values=(0.8, 0.95),
            omega_values=(0.1, 0.2),
            seed=42,
        )
    )
    zeros = torch.zeros(1, 30, 1)
    initial = torch.ones(1, 2, 2)
    _, last_state = model.forward(zeros, initial_state=initial, return_last=True)

    assert torch.all(model.rho < 1.0)
    assert torch.linalg.vector_norm(last_state) < torch.linalg.vector_norm(initial)


def test_oscillatory_grid_deterministic_seed() -> None:
    x = torch.randn(2, 20, 1)
    cfg = OscillatoryGridConfig(input_dim=1, num_modules=3, features_per_module=4, seed=43)
    a = OscillatoryGridReservoir(cfg)
    b = OscillatoryGridReservoir(cfg)

    assert torch.allclose(a(x), b(x))


def test_mgrn_oscillatory_grid_shape_and_raw_features() -> None:
    x = torch.randn(2, 16, 2)
    model = MGRNOscillatoryGridReservoir(
        MGRNOscillatoryGridConfig(input_dim=2, num_oscillators=5, features_per_module=6, seed=44)
    )

    states = model(x)

    assert states.shape == (2, 16, model.reservoir_dim)
    assert model.reservoir_dim == 2 * 5 + 5 + 2 * 5 + 2 * 6
    assert torch.all(model.rho < 1.0)
