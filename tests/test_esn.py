from __future__ import annotations

import torch

from grid_reservoir.models import ESNConfig, EchoStateNetwork


def test_mgrn_esn_forward_shape_and_seed() -> None:
    x = torch.randn(3, 20, 2)
    cfg = ESNConfig(input_dim=2, reservoir_size=31, seed=101)
    a = EchoStateNetwork(cfg)
    b = EchoStateNetwork(cfg)

    assert a(x).shape == (3, 20, 31)
    assert torch.allclose(a(x), b(x))


def test_mgrn_esn_spectral_radius() -> None:
    model = EchoStateNetwork(ESNConfig(input_dim=1, reservoir_size=24, spectral_radius=0.8, seed=102))
    radius = torch.linalg.eigvals(model.recurrent_weights).abs().max().real.item()

    assert abs(radius - 0.8) < 1e-4
