"""Closed-form ridge readout training."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from grid_reservoir.utils.math import flatten_time_batch


@dataclass
class RidgeReadout:
    """Linear ridge-regression readout for fixed reservoir states."""

    alpha: float = 1e-4
    fit_intercept: bool = True

    weight: torch.Tensor | None = None

    def fit(self, states: torch.Tensor, targets: torch.Tensor, washout: int = 0) -> "RidgeReadout":
        """Fit W in Y ~= X W using a stable linear solve."""

        x = flatten_time_batch(states.detach(), washout=washout).to(torch.float64)
        y = flatten_time_batch(targets.detach(), washout=washout).to(torch.float64)
        if x.shape[0] != y.shape[0]:
            raise ValueError("states and targets flatten to different sample counts")
        if self.fit_intercept:
            x = torch.cat([x, torch.ones(x.shape[0], 1, dtype=x.dtype, device=x.device)], dim=1)
        gram = x.T @ x
        reg = self.alpha * torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
        if self.fit_intercept:
            reg[-1, -1] = 0.0
        self.weight = torch.linalg.solve(gram + reg, x.T @ y).to(states.dtype)
        return self

    def predict(self, states: torch.Tensor) -> torch.Tensor:
        """Predict for [B, T, D] or [T, D] states."""

        if self.weight is None:
            raise RuntimeError("readout must be fitted before prediction")
        unbatched = states.ndim == 2
        x = states.detach().unsqueeze(0) if unbatched else states.detach()
        if self.fit_intercept:
            x = torch.cat([x, torch.ones(*x.shape[:-1], 1, dtype=x.dtype, device=x.device)], dim=-1)
        y = x @ self.weight.to(device=x.device, dtype=x.dtype)
        return y.squeeze(0) if unbatched else y

    @property
    def num_trainable_parameters(self) -> int:
        return 0 if self.weight is None else int(self.weight.numel())
