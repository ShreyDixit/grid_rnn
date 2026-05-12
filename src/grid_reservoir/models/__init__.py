"""Reservoir model implementations."""

from grid_reservoir.models.esn import ESNConfig, EchoStateNetwork
from grid_reservoir.models.hybrid import HybridReservoir
from grid_reservoir.models.modular_grid import MGRNConfig, ModularGridReservoir
from grid_reservoir.models.msgmn import MSGMNConfig, MultiScaleGridMemoryNetwork
from grid_reservoir.models.oscillatory_grid import OscillatoryGridConfig, OscillatoryGridReservoir
from grid_reservoir.models.readouts import TorchLinearReadout, train_readout

__all__ = [
    "ESNConfig",
    "EchoStateNetwork",
    "HybridReservoir",
    "MGRNConfig",
    "MSGMNConfig",
    "ModularGridReservoir",
    "MultiScaleGridMemoryNetwork",
    "OscillatoryGridConfig",
    "OscillatoryGridReservoir",
    "TorchLinearReadout",
    "train_readout",
]
