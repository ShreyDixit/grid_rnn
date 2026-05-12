"""Synthetic benchmark generators for reservoir computing experiments."""

from grid_rnn.data.narma import generate_narma
from grid_rnn.data.path_integration import generate_path_integration
from grid_rnn.data.synthetic import (
    SequenceDataset,
    generate_delayed_memory,
    generate_mackey_glass,
    generate_quasiperiodic,
)

__all__ = [
    "SequenceDataset",
    "generate_delayed_memory",
    "generate_mackey_glass",
    "generate_narma",
    "generate_path_integration",
    "generate_quasiperiodic",
]
