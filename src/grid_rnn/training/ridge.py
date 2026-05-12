"""Closed-form ridge readout training."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from grid_rnn.utils.math import flatten_time_batch


@dataclass
class RidgeReadout:
    """Linear ridge-regression readout for fixed reservoir states.

    The reservoir states are treated as fixed features. Fitting this readout
    does not backpropagate through time or update reservoir parameters.
    """

    alpha: float = 1e-4
    fit_intercept: bool = True
    standardize: bool = True

    weight: torch.Tensor | None = None
    x_mean: torch.Tensor | None = None
    x_std: torch.Tensor | None = None

    def fit(self, states: torch.Tensor, targets: torch.Tensor, washout: int = 0) -> "RidgeReadout":
        """Fit W in Y ~= X W using a numerically stable linear solve."""

        x = flatten_time_batch(states.detach(), washout=washout).to(torch.float64)
        y = flatten_time_batch(targets.detach(), washout=washout).to(torch.float64)
        if x.shape[0] != y.shape[0]:
            raise ValueError("states and targets must flatten to the same number of samples")
        if self.standardize:
            self.x_mean = x.mean(dim=0, keepdim=True)
            self.x_std = x.std(dim=0, keepdim=True).clamp_min(1e-8)
            x = (x - self.x_mean) / self.x_std
        else:
            self.x_mean = None
            self.x_std = None
        if self.fit_intercept:
            ones = torch.ones(x.shape[0], 1, dtype=x.dtype, device=x.device)
            x = torch.cat([x, ones], dim=1)
        gram = x.T @ x
        reg = self.alpha * torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
        if self.fit_intercept:
            reg[-1, -1] = 0.0
        rhs = x.T @ y
        self.weight = torch.linalg.solve(gram + reg, rhs).to(states.dtype)
        if self.x_mean is not None:
            self.x_mean = self.x_mean.to(states.dtype)
        if self.x_std is not None:
            self.x_std = self.x_std.to(states.dtype)
        return self

    def predict(self, states: torch.Tensor) -> torch.Tensor:
        """Predict targets for [B, T, D] or [T, D] reservoir states."""

        if self.weight is None:
            raise RuntimeError("readout must be fitted before predict")
        unbatched = states.ndim == 2
        x = states.detach()
        if unbatched:
            x = x.unsqueeze(0)
        if self.standardize and self.x_mean is not None and self.x_std is not None:
            mean = self.x_mean.to(device=x.device, dtype=x.dtype)
            std = self.x_std.to(device=x.device, dtype=x.dtype)
            x = (x - mean) / std
        if self.fit_intercept:
            ones = torch.ones(*x.shape[:-1], 1, dtype=x.dtype, device=x.device)
            x = torch.cat([x, ones], dim=-1)
        y = x @ self.weight.to(device=x.device, dtype=x.dtype)
        return y.squeeze(0) if unbatched else y

    @property
    def num_trainable_parameters(self) -> int:
        """Number of trained readout parameters."""

        return 0 if self.weight is None else int(self.weight.numel())
