"""Hybrid reservoirs that concatenate ESN and GCRN features."""

from __future__ import annotations

import torch

from grid_rnn.models.esn import ESNConfig, EchoStateNetwork
from grid_rnn.models.gcrn import GCRNConfig, GridCellReservoirNetwork


class HybridReservoir:
    """Concatenate a vanilla ESN reservoir with GCRN toroidal features."""

    def __init__(self, esn_config: ESNConfig, gcrn_config: GCRNConfig):
        if esn_config.input_dim != gcrn_config.input_dim:
            raise ValueError("ESN and GCRN input dimensions must match")
        self.esn = EchoStateNetwork(esn_config)
        self.gcrn = GridCellReservoirNetwork(gcrn_config)

    @property
    def input_dim(self) -> int:
        return self.esn.input_dim

    @property
    def reservoir_dim(self) -> int:
        return self.esn.reservoir_dim + self.gcrn.reservoir_dim

    @torch.no_grad()
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return concatenated reservoir states."""

        esn_states = self.esn.forward(inputs)
        gcrn_states = self.gcrn.forward(inputs)
        return torch.cat([esn_states, gcrn_states], dim=-1)

    __call__ = forward
