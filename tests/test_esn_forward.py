from __future__ import annotations

import torch

from grid_rnn.models import ESNConfig, EchoStateNetwork


def test_esn_is_deterministic_without_noise() -> None:
    x = torch.randn(2, 20, 3)
    cfg = ESNConfig(input_dim=3, reservoir_size=24, spectral_radius=0.7, seed=21)
    a = EchoStateNetwork(cfg)
    b = EchoStateNetwork(cfg)

    assert torch.allclose(a(x), b(x))


def test_esn_spectral_radius_is_scaled() -> None:
    model = EchoStateNetwork(ESNConfig(input_dim=1, reservoir_size=20, spectral_radius=0.75, seed=22))
    radius = torch.linalg.eigvals(model.recurrent_weights).abs().max().real.item()

    assert abs(radius - 0.75) < 1e-4
