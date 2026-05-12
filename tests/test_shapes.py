from __future__ import annotations

import torch

from grid_rnn.models import (
    ESNConfig,
    EchoStateNetwork,
    GCRNConfig,
    GridCellReservoirNetwork,
    HybridReservoir,
    OscillatoryGridConfig,
    OscillatoryGridReservoir,
)


def test_reservoir_shapes_batched() -> None:
    x = torch.randn(4, 12, 3)
    esn = EchoStateNetwork(ESNConfig(input_dim=3, reservoir_size=17, seed=1))
    gcrn = GridCellReservoirNetwork(
        GCRNConfig(input_dim=3, num_modules=2, phase_dim=2, features_per_module=5, seed=2)
    )
    hybrid = HybridReservoir(
        ESNConfig(input_dim=3, reservoir_size=11, seed=3),
        GCRNConfig(input_dim=3, num_modules=2, phase_dim=2, features_per_module=4, seed=4),
    )
    osc = OscillatoryGridReservoir(OscillatoryGridConfig(input_dim=3, num_modules=4, seed=7))

    assert esn(x).shape == (4, 12, esn.reservoir_dim)
    assert gcrn(x).shape == (4, 12, gcrn.reservoir_dim)
    assert hybrid(x).shape == (4, 12, hybrid.reservoir_dim)
    assert osc(x).shape == (4, 12, osc.reservoir_dim)


def test_reservoir_shapes_unbatched() -> None:
    x = torch.randn(12, 2)
    esn = EchoStateNetwork(ESNConfig(input_dim=2, reservoir_size=13, seed=5))
    gcrn = GridCellReservoirNetwork(
        GCRNConfig(input_dim=2, num_modules=3, phase_dim=2, features_per_module=4, seed=6)
    )

    assert esn(x).shape == (12, esn.reservoir_dim)
    assert gcrn(x).shape == (12, gcrn.reservoir_dim)
