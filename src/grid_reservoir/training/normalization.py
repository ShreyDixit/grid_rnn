"""State normalization and validation selection helpers."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from grid_reservoir.training.evaluation import nrmse
from grid_reservoir.training.ridge import RidgeReadout
from grid_reservoir.utils.config import HYBRID_GAMMAS, RIDGE_ALPHAS
from grid_reservoir.utils.math import ensure_batched_sequence, flatten_window, sequence_window

DEFAULT_GROUP_WEIGHTS: dict[str, float] = {
    "osc_raw": 1.0,
    "osc_fourier": 1.0,
    "phase_sincos": 1.0,
    "phase_fourier": 1.0,
    "beat": 0.3,
}

DEFAULT_GROUP_WEIGHT_SWEEP: dict[str, tuple[float, ...]] = {
    "osc": (0.3, 1.0),
    "phase": (0.0, 0.1, 0.3, 1.0),
    "beat": (0.0, 0.03, 0.1, 0.3, 1.0),
}


@dataclass(frozen=True)
class FeatureStandardizer:
    """Train-window-only feature standardization."""

    mean: torch.Tensor
    std: torch.Tensor

    @classmethod
    def fit(cls, states: torch.Tensor, start: int = 0, end: int | None = None) -> "FeatureStandardizer":
        flat = flatten_window(states.detach(), start=start, end=end).to(torch.float64)
        return cls(
            mean=flat.mean(dim=0, keepdim=True).to(states.dtype),
            std=flat.std(dim=0, keepdim=True).clamp_min(1e-8).to(states.dtype),
        )

    def transform(self, states: torch.Tensor) -> torch.Tensor:
        x, unbatched = ensure_batched_sequence(states.detach())
        y = (x - self.mean.to(device=x.device, dtype=x.dtype)) / self.std.to(device=x.device, dtype=x.dtype)
        return y.squeeze(0) if unbatched else y


def concat_standardized(
    blocks: list[torch.Tensor],
    standardizers: list[FeatureStandardizer],
    gamma: float | None = None,
) -> torch.Tensor:
    """Standardize blocks independently and concatenate.

    If gamma is provided, the second block is scaled by gamma. This is used for
    ESN+MGRN hybrids so gamma=0 recovers ESN-only features.
    """

    if len(blocks) != len(standardizers):
        raise ValueError("blocks and standardizers must have the same length")
    parts = []
    for idx, (block, standardizer) in enumerate(zip(blocks, standardizers, strict=True)):
        scale = 1.0
        if gamma is not None and idx == 1:
            scale = gamma
        parts.append(scale * standardizer.transform(block))
    return torch.cat(parts, dim=-1)


@dataclass(frozen=True)
class ReadoutSelection:
    readout: RidgeReadout
    standardizers: list[FeatureStandardizer]
    alpha: float
    gamma: float | None
    val_nrmse: float
    trace: list[dict[str, float | None]] = field(default_factory=list)

    def transform(self, blocks: list[torch.Tensor]) -> torch.Tensor:
        return concat_standardized(blocks, self.standardizers, gamma=self.gamma)


def _validation_start(time_steps: int, washout: int, validation_fraction: float) -> int:
    val_start = int(round(time_steps * (1.0 - validation_fraction)))
    return min(max(washout + 2, val_start), time_steps - 1)


def select_readout(
    train_blocks: list[torch.Tensor],
    targets: torch.Tensor,
    washout: int,
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
    gammas: tuple[float, ...] | None = None,
    validation_fraction: float = 0.25,
) -> ReadoutSelection:
    """Select ridge alpha and optional hybrid gamma on a validation window."""

    if len(train_blocks) not in (1, 2):
        raise ValueError("expected one state block or an ESN+reservoir hybrid")
    if gammas is not None and len(train_blocks) != 2:
        raise ValueError("gamma sweep only applies to two-branch hybrids")
    t_steps = targets.shape[1] if targets.ndim == 3 else targets.shape[0]
    fit_end = _validation_start(t_steps, washout=washout, validation_fraction=validation_fraction)
    gamma_values: tuple[float | None, ...] = (None,) if gammas is None else tuple(gammas)
    best_score = float("inf")
    best_alpha = alphas[0]
    best_gamma: float | None = None
    trace: list[dict[str, float | None]] = []
    for gamma in gamma_values:
        standardizers = [FeatureStandardizer.fit(block, start=washout, end=fit_end) for block in train_blocks]
        features = concat_standardized(train_blocks, standardizers, gamma=gamma)
        x_fit = sequence_window(features, start=washout, end=fit_end)
        y_fit = sequence_window(targets, start=washout, end=fit_end)
        x_val = sequence_window(features, start=fit_end, end=None)
        y_val = sequence_window(targets, start=fit_end, end=None)
        for alpha in alphas:
            readout = RidgeReadout(alpha=alpha).fit(x_fit, y_fit, washout=0)
            score = nrmse(y_val, readout.predict(x_val), washout=0)
            trace.append({"alpha": float(alpha), "gamma": gamma, "val_nrmse": score})
            if score < best_score:
                best_score = score
                best_alpha = alpha
                best_gamma = gamma
    final_standardizers = [FeatureStandardizer.fit(block, start=washout, end=None) for block in train_blocks]
    final_features = concat_standardized(train_blocks, final_standardizers, gamma=best_gamma)
    final_readout = RidgeReadout(alpha=best_alpha).fit(final_features, targets, washout=washout)
    return ReadoutSelection(final_readout, final_standardizers, best_alpha, best_gamma, best_score, trace)


@dataclass(frozen=True)
class GroupReadoutSelection:
    readout: RidgeReadout
    standardizers: dict[str, FeatureStandardizer]
    alpha: float
    group_weights: dict[str, float]
    val_nrmse: float
    trace: list[dict[str, float]] = field(default_factory=list)

    def transform(self, states: torch.Tensor, group_slices: dict[str, tuple[int, int]]) -> torch.Tensor:
        return transform_grouped_features(states, group_slices, self.standardizers, self.group_weights)


def _group_scale(group: str, weights: dict[str, float]) -> float:
    if group.startswith("osc_"):
        return weights.get("osc", weights.get(group, DEFAULT_GROUP_WEIGHTS.get(group, 1.0)))
    if group.startswith("phase_"):
        return weights.get("phase", weights.get(group, DEFAULT_GROUP_WEIGHTS.get(group, 1.0)))
    return weights.get(group, DEFAULT_GROUP_WEIGHTS.get(group, 1.0))


def fit_group_standardizers(
    states: torch.Tensor,
    group_slices: dict[str, tuple[int, int]],
    start: int,
    end: int | None,
) -> dict[str, FeatureStandardizer]:
    """Fit independent train-window standardizers for each feature group."""

    return {
        group: FeatureStandardizer.fit(states[..., sl[0] : sl[1]], start=start, end=end)
        for group, sl in group_slices.items()
    }


def transform_grouped_features(
    states: torch.Tensor,
    group_slices: dict[str, tuple[int, int]],
    standardizers: dict[str, FeatureStandardizer],
    group_weights: dict[str, float] | None = None,
) -> torch.Tensor:
    """Standardize and scale feature groups independently."""

    weights = DEFAULT_GROUP_WEIGHTS if group_weights is None else group_weights
    parts = []
    for group, (start, end) in group_slices.items():
        transformed = standardizers[group].transform(states[..., start:end])
        parts.append(_group_scale(group, weights) * transformed)
    return torch.cat(parts, dim=-1)


def _weight_candidates(
    sweep: bool,
    base: dict[str, float] | None,
    sweep_values: dict[str, tuple[float, ...]] | None,
) -> list[dict[str, float]]:
    defaults = dict(DEFAULT_GROUP_WEIGHTS)
    if base is not None:
        defaults.update(base)
    if not sweep:
        return [defaults]
    values = DEFAULT_GROUP_WEIGHT_SWEEP if sweep_values is None else sweep_values
    candidates = []
    for osc in values.get("osc", (1.0,)):
        for phase in values.get("phase", (1.0,)):
            for beat in values.get("beat", (0.3,)):
                candidate = dict(defaults)
                candidate.update(
                    {
                        "osc": float(osc),
                        "phase": float(phase),
                        "beat": float(beat),
                    }
                )
                candidates.append(candidate)
    return candidates


def select_group_readout(
    train_states: torch.Tensor,
    targets: torch.Tensor,
    group_slices: dict[str, tuple[int, int]],
    washout: int,
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
    group_weights: dict[str, float] | None = None,
    sweep_group_weights: bool = False,
    sweep_values: dict[str, tuple[float, ...]] | None = None,
    validation_fraction: float = 0.25,
) -> GroupReadoutSelection:
    """Select ridge alpha and optional group weights for MSGMN features."""

    t_steps = targets.shape[1] if targets.ndim == 3 else targets.shape[0]
    fit_end = _validation_start(t_steps, washout=washout, validation_fraction=validation_fraction)
    candidates = _weight_candidates(sweep_group_weights, group_weights, sweep_values)
    best_score = float("inf")
    best_alpha = alphas[0]
    best_weights = candidates[0]
    trace: list[dict[str, float]] = []
    standardizers = fit_group_standardizers(train_states, group_slices, start=washout, end=fit_end)
    for weights in candidates:
        features = transform_grouped_features(train_states, group_slices, standardizers, weights)
        x_fit = sequence_window(features, start=washout, end=fit_end)
        y_fit = sequence_window(targets, start=washout, end=fit_end)
        x_val = sequence_window(features, start=fit_end, end=None)
        y_val = sequence_window(targets, start=fit_end, end=None)
        for alpha in alphas:
            readout = RidgeReadout(alpha=alpha).fit(x_fit, y_fit, washout=0)
            score = nrmse(y_val, readout.predict(x_val), washout=0)
            trace.append(
                {
                    "alpha": float(alpha),
                    "osc": float(weights.get("osc", weights.get("osc_raw", 1.0))),
                    "phase": float(weights.get("phase", weights.get("phase_sincos", 1.0))),
                    "beat": float(weights.get("beat", 0.3)),
                    "val_nrmse": float(score),
                }
            )
            if score < best_score:
                best_score = score
                best_alpha = alpha
                best_weights = dict(weights)
    final_standardizers = fit_group_standardizers(train_states, group_slices, start=washout, end=None)
    final_features = transform_grouped_features(train_states, group_slices, final_standardizers, best_weights)
    final_readout = RidgeReadout(alpha=best_alpha).fit(final_features, targets, washout=washout)
    return GroupReadoutSelection(final_readout, final_standardizers, best_alpha, best_weights, best_score, trace)
