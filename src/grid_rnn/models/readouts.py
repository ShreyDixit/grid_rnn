"""Optional trainable readout-only optimization with PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from grid_rnn.utils.math import flatten_time_batch


class TorchLinearReadout(torch.nn.Module):
    """A linear readout layer for fixed reservoir states."""

    def __init__(self, input_dim: int, output_dim: int, bias: bool = True):
        super().__init__()
        self.linear = torch.nn.Linear(input_dim, output_dim, bias=bias)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.linear(states)


@dataclass(frozen=True)
class OptimizerReadoutResult:
    """Training result for optional readout-only optimizers."""

    model: TorchLinearReadout
    losses: list[float]


def _train_readout_with_optimizer(
    states: torch.Tensor,
    targets: torch.Tensor,
    optimizer_name: str,
    epochs: int = 200,
    lr: float = 1e-3,
    washout: int = 0,
    weight_decay: float = 0.0,
) -> OptimizerReadoutResult:
    """Train only a linear readout on detached reservoir states."""

    x = flatten_time_batch(states.detach(), washout=washout)
    y = flatten_time_batch(targets.detach(), washout=washout)
    model = TorchLinearReadout(x.shape[-1], y.shape[-1]).to(device=x.device, dtype=x.dtype)
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError("optimizer_name must be 'adam' or 'sgd'")
    losses: list[float] = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.mean((model(x) - y) ** 2)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().item()))
    return OptimizerReadoutResult(model=model, losses=losses)


def train_readout_adam(
    states: torch.Tensor,
    targets: torch.Tensor,
    epochs: int = 200,
    lr: float = 1e-3,
    washout: int = 0,
    weight_decay: float = 0.0,
) -> OptimizerReadoutResult:
    """Train only a linear readout with Adam on detached reservoir states."""

    return _train_readout_with_optimizer(
        states=states,
        targets=targets,
        optimizer_name="adam",
        epochs=epochs,
        lr=lr,
        washout=washout,
        weight_decay=weight_decay,
    )


def train_readout_sgd(
    states: torch.Tensor,
    targets: torch.Tensor,
    epochs: int = 200,
    lr: float = 1e-2,
    washout: int = 0,
    weight_decay: float = 0.0,
) -> OptimizerReadoutResult:
    """Train only a linear readout with SGD on detached reservoir states."""

    return _train_readout_with_optimizer(
        states=states,
        targets=targets,
        optimizer_name="sgd",
        epochs=epochs,
        lr=lr,
        washout=washout,
        weight_decay=weight_decay,
    )
