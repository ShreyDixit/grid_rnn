"""Grid-cell-inspired reservoir recurrent networks.

This package is a research prototype. It implements fixed recurrent
reservoirs with trainable readouts so temporal tasks can be evaluated without
backpropagation through time through the reservoir dynamics.
"""

from grid_rnn.models.esn import ESNConfig, EchoStateNetwork
from grid_rnn.models.gcrn import GCRNConfig, GridCellReservoirNetwork
from grid_rnn.models.hybrid import HybridReservoir
from grid_rnn.models.oscillatory import OscillatoryGridConfig, OscillatoryGridReservoir
from grid_rnn.training.ridge import RidgeReadout

__all__ = [
    "ESNConfig",
    "EchoStateNetwork",
    "GCRNConfig",
    "GridCellReservoirNetwork",
    "HybridReservoir",
    "OscillatoryGridConfig",
    "OscillatoryGridReservoir",
    "RidgeReadout",
]
