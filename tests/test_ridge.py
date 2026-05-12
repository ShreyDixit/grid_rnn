from __future__ import annotations

import torch

from grid_rnn.training.ridge import RidgeReadout
from grid_reservoir.training.ridge import RidgeReadout as MGRNRidgeReadout


def test_ridge_recovers_linear_mapping() -> None:
    states = torch.randn(3, 40, 2)
    targets = torch.empty(3, 40, 1)
    targets[..., 0] = 2.0 * states[..., 0] - 3.0 * states[..., 1] + 0.5

    readout = RidgeReadout(alpha=1e-8, fit_intercept=True, standardize=False)
    readout.fit(states, targets, washout=2)
    pred = readout.predict(states)

    assert torch.mean((pred[:, 2:, :] - targets[:, 2:, :]) ** 2).item() < 1e-8
    assert readout.num_trainable_parameters == 3


def test_ridge_predict_requires_fit() -> None:
    readout = RidgeReadout()
    try:
        readout.predict(torch.randn(1, 5, 3))
    except RuntimeError as exc:
        assert "fitted" in str(exc)
    else:
        raise AssertionError("predict should fail before fit")


def test_mgrn_ridge_recovers_linear_mapping() -> None:
    states = torch.randn(2, 35, 3)
    targets = torch.empty(2, 35, 1)
    targets[..., 0] = states[..., 0] - 2.0 * states[..., 1] + 0.25 * states[..., 2] - 0.1

    readout = MGRNRidgeReadout(alpha=1e-8).fit(states, targets, washout=3)
    pred = readout.predict(states)

    assert torch.mean((pred[:, 3:, :] - targets[:, 3:, :]) ** 2).item() < 1e-8
