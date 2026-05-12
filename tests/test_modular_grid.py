from __future__ import annotations

import torch

from grid_reservoir.models import MGRNConfig, ModularGridReservoir


def test_modular_grid_forward_shape_and_no_nans() -> None:
    x = torch.randn(2, 18, 3)
    model = ModularGridReservoir(
        MGRNConfig(input_dim=3, num_modules=3, oscillators_per_module=4, features_per_module=5, seed=111)
    )

    states = model(x)

    assert states.shape == (2, 18, model.reservoir_dim)
    assert torch.isfinite(states).all()


def test_modular_grid_seed_determinism() -> None:
    x = torch.randn(2, 18, 1)
    cfg = MGRNConfig(input_dim=1, num_modules=4, oscillators_per_module=4, seed=112)

    assert torch.allclose(ModularGridReservoir(cfg)(x), ModularGridReservoir(cfg)(x))


def test_modular_grid_bounded_for_small_coupling() -> None:
    x = torch.randn(2, 80, 1)
    model = ModularGridReservoir(
        MGRNConfig(
            input_dim=1,
            num_modules=4,
            oscillators_per_module=4,
            coupling_strength=0.01,
            coupling_topology="adjacent_plus_random",
            seed=113,
        )
    )
    states, (last_state, _) = model.forward(x, return_last=True)

    assert model.max_rho < 1.0
    assert torch.isfinite(states).all()
    assert float(last_state.abs().max().item()) < 25.0


def test_coupling_topologies_create_expected_edges() -> None:
    none = ModularGridReservoir(MGRNConfig(input_dim=1, num_modules=4, coupling_topology="none", seed=114))
    adjacent = ModularGridReservoir(MGRNConfig(input_dim=1, num_modules=4, coupling_topology="adjacent", seed=114))
    ring = ModularGridReservoir(MGRNConfig(input_dim=1, num_modules=4, coupling_topology="ring", seed=114))

    assert int(none.adjacency.sum().item()) == 0
    assert int(adjacent.adjacency.sum().item()) == 6
    assert int(ring.adjacency.sum().item()) == 8
