"""Shared dataset container."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass(frozen=True)
class SequenceDataset:
    """Batched temporal inputs and targets."""

    inputs: torch.Tensor
    targets: torch.Tensor
    name: str
    metadata: dict[str, Any] = field(default_factory=dict)
