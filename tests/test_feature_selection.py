from __future__ import annotations

import torch

from grid_rnn.training.features import FeatureStandardizer
from grid_rnn.training.selection import select_ridge_readout


def test_standardizer_uses_train_window_only() -> None:
    train = torch.tensor([[[0.0], [2.0], [4.0], [6.0]]])
    test = torch.tensor([[[100.0], [200.0]]])

    standardizer = FeatureStandardizer.fit(train, start=0, end=2)
    transformed_test = standardizer.transform(test)

    assert torch.allclose(standardizer.mean, torch.tensor([[1.0]]))
    assert transformed_test.mean() > 50.0


def test_gamma_zero_hybrid_matches_esn_only_readout() -> None:
    gen = torch.Generator().manual_seed(44)
    esn_states = torch.randn(2, 30, 5, generator=gen)
    grid_states = torch.randn(2, 30, 7, generator=gen)
    targets = torch.randn(2, 30, 1, generator=gen)
    washout = 4

    esn_selection = select_ridge_readout(
        train_blocks=[esn_states],
        targets=targets,
        washout=washout,
        alphas=(1e-4,),
        gammas=None,
        validation_fraction=0.25,
    )
    hybrid_selection = select_ridge_readout(
        train_blocks=[esn_states, grid_states],
        targets=targets,
        washout=washout,
        alphas=(1e-4,),
        gammas=(0.0,),
        validation_fraction=0.25,
    )

    esn_pred = esn_selection.readout.predict(esn_selection.transform([esn_states]))
    hybrid_pred = hybrid_selection.readout.predict(hybrid_selection.transform([esn_states, grid_states]))

    assert torch.allclose(esn_pred, hybrid_pred, atol=1e-5, rtol=1e-5)
