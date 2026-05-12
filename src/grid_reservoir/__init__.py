"""Modular Grid Reservoir Network research prototype.

The package implements fixed reservoir architectures inspired by damped
oscillatory grid-cell modules. The default workflow trains only linear readouts
with ridge regression, avoiding BPTT through recurrent reservoir dynamics.
"""

from grid_reservoir.models.esn import ESNConfig, EchoStateNetwork
from grid_reservoir.models.modular_grid import MGRNConfig, ModularGridReservoir
from grid_reservoir.models.msgmn import MSGMNConfig, MultiScaleGridMemoryNetwork
from grid_reservoir.models.oscillatory_grid import OscillatoryGridConfig, OscillatoryGridReservoir

__all__ = [
    "ESNConfig",
    "EchoStateNetwork",
    "MGRNConfig",
    "MSGMNConfig",
    "ModularGridReservoir",
    "MultiScaleGridMemoryNetwork",
    "OscillatoryGridConfig",
    "OscillatoryGridReservoir",
]
