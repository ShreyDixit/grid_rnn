"""Synthetic benchmark generators for MGRN experiments."""

from grid_reservoir.data.delayed_memory import generate_delayed_memory
from grid_reservoir.data.mackey_glass import generate_mackey_glass
from grid_reservoir.data.narma import generate_narma
from grid_reservoir.data.path_integration import generate_path_integration, oracle_path_integration_predictions
from grid_reservoir.data.quasiperiodic import generate_quasiperiodic
from grid_reservoir.data.synthetic import SequenceDataset

__all__ = [
    "SequenceDataset",
    "generate_delayed_memory",
    "generate_mackey_glass",
    "generate_narma",
    "generate_path_integration",
    "oracle_path_integration_predictions",
    "generate_quasiperiodic",
]
