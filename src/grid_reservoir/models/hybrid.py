"""Hybrid ESN + MGRN reservoir container."""

from __future__ import annotations

import torch

from grid_reservoir.models.esn import EchoStateNetwork
from grid_reservoir.models.modular_grid import ModularGridReservoir


class HybridReservoir:
    """Container that computes ESN and MGRN state blocks.

    Standardization and gamma scaling are handled by
    grid_reservoir.training.normalization so train statistics do not leak.
    """

    def __init__(self, esn: EchoStateNetwork, mgrn: ModularGridReservoir):
        if esn.input_dim != mgrn.input_dim:
            raise ValueError("ESN and MGRN input dimensions must match")
        self.esn = esn
        self.mgrn = mgrn

    @property
    def reservoir_dim(self) -> int:
        return self.esn.reservoir_dim + self.mgrn.reservoir_dim

    @torch.no_grad()
    def forward_blocks(self, inputs: torch.Tensor) -> list[torch.Tensor]:
        return [self.esn.forward(inputs), self.mgrn.forward(inputs)]

    @torch.no_grad()
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.cat(self.forward_blocks(inputs), dim=-1)

    __call__ = forward
