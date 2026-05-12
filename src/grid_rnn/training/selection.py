"""Validation-based ridge and hybrid feature selection."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from grid_rnn.training.evaluation import nrmse
from grid_rnn.training.features import FeatureStandardizer, concatenate_standardized_blocks, sequence_window
from grid_rnn.training.ridge import RidgeReadout

DEFAULT_RIDGE_ALPHAS: tuple[float, ...] = (
    1e-8,
    1e-7,
    1e-6,
    1e-5,
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
    10.0,
)
DEFAULT_GAMMAS: tuple[float, ...] = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)


@dataclass(frozen=True)
class ReadoutSelection:
    """Selected readout and preprocessing state."""

    readout: RidgeReadout
    standardizers: list[FeatureStandardizer]
    alpha: float
    gamma: float | None
    val_nrmse: float
    trace: list[dict[str, float | None]] = field(default_factory=list)

    def transform(self, blocks: list[torch.Tensor]) -> torch.Tensor:
        """Transform sequence blocks with the selected train-set statistics."""

        scales = [1.0] if self.gamma is None else [1.0, self.gamma]
        return concatenate_standardized_blocks(blocks, self.standardizers, scales=scales)


def _split_end(time_steps: int, washout: int, validation_fraction: float) -> int:
    if not 0.0 < validation_fraction < 0.8:
        raise ValueError("validation_fraction must be in (0, 0.8)")
    val_start = int(round(time_steps * (1.0 - validation_fraction)))
    return min(max(washout + 2, val_start), time_steps - 1)


def select_ridge_readout(
    train_blocks: list[torch.Tensor],
    targets: torch.Tensor,
    washout: int,
    alphas: tuple[float, ...] = DEFAULT_RIDGE_ALPHAS,
    gammas: tuple[float, ...] | None = None,
    validation_fraction: float = 0.25,
) -> ReadoutSelection:
    """Select alpha and optional grid gamma on a validation time window.

    Standardization statistics are fit from the readout-training window only.
    For hybrid blocks, the first block is left at scale 1 and the second block
    is multiplied by gamma after independent standardization.
    """

    if len(train_blocks) not in (1, 2):
        raise ValueError("expected one block or a two-block hybrid")
    if gammas is not None and len(train_blocks) != 2:
        raise ValueError("gamma sweep is only defined for two-block hybrids")
    time_steps = targets.shape[1] if targets.ndim == 3 else targets.shape[0]
    fit_end = _split_end(time_steps, washout=washout, validation_fraction=validation_fraction)
    gamma_values: tuple[float | None, ...] = (None,) if gammas is None else tuple(gammas)

    best_score = float("inf")
    best_alpha = alphas[0]
    best_gamma: float | None = None
    trace: list[dict[str, float | None]] = []

    for gamma in gamma_values:
        scales = [1.0] if gamma is None else [1.0, float(gamma)]
        standardizers = [FeatureStandardizer.fit(block, start=washout, end=fit_end) for block in train_blocks]
        features = concatenate_standardized_blocks(train_blocks, standardizers, scales=scales)
        x_fit = sequence_window(features, start=washout, end=fit_end)
        y_fit = sequence_window(targets, start=washout, end=fit_end)
        x_val = sequence_window(features, start=fit_end, end=None)
        y_val = sequence_window(targets, start=fit_end, end=None)
        for alpha in alphas:
            readout = RidgeReadout(alpha=alpha, fit_intercept=True, standardize=False)
            readout.fit(x_fit, y_fit, washout=0)
            val_pred = readout.predict(x_val)
            score = nrmse(y_val, val_pred, washout=0)
            trace.append(
                {
                    "alpha": float(alpha),
                    "gamma": None if gamma is None else float(gamma),
                    "val_nrmse": float(score),
                }
            )
            if score < best_score:
                best_score = score
                best_alpha = float(alpha)
                best_gamma = None if gamma is None else float(gamma)

    final_scales = [1.0] if best_gamma is None else [1.0, best_gamma]
    final_standardizers = [FeatureStandardizer.fit(block, start=washout, end=None) for block in train_blocks]
    final_features = concatenate_standardized_blocks(train_blocks, final_standardizers, scales=final_scales)
    final_readout = RidgeReadout(alpha=best_alpha, fit_intercept=True, standardize=False)
    final_readout.fit(final_features, targets, washout=washout)
    return ReadoutSelection(
        readout=final_readout,
        standardizers=final_standardizers,
        alpha=best_alpha,
        gamma=best_gamma,
        val_nrmse=best_score,
        trace=trace,
    )
