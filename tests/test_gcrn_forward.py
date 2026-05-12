from __future__ import annotations

import torch

from grid_rnn.models import GCRNConfig, GridCellReservoirNetwork


def test_gcrn_is_deterministic_without_noise() -> None:
    x = torch.randn(2, 25, 1)
    cfg = GCRNConfig(
        input_dim=1,
        num_modules=3,
        phase_dim=2,
        features_per_module=6,
        sparse_mixing=True,
        seed=11,
    )
    a = GridCellReservoirNetwork(cfg)
    b = GridCellReservoirNetwork(cfg)

    assert torch.allclose(a(x), b(x))


def test_gcrn_forward_returns_bounded_finite_features() -> None:
    x = torch.randn(2, 30, 2)
    model = GridCellReservoirNetwork(
        GCRNConfig(input_dim=2, num_modules=2, features_per_module=8, noise_std=0.0, seed=12)
    )
    states, last_phase = model.forward(x, return_last=True)

    assert torch.isfinite(states).all()
    assert torch.isfinite(last_phase).all()
    assert torch.all(last_phase >= 0.0)
    assert torch.all(last_phase < 2.0 * torch.pi)
