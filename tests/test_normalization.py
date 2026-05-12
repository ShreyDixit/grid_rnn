from __future__ import annotations

import torch

from grid_reservoir.training import FeatureStandardizer, select_readout


def test_mgrn_standardization_uses_train_statistics_only() -> None:
    train = torch.tensor([[[0.0], [2.0], [100.0]]])
    test = torch.tensor([[[1000.0]]])

    normalizer = FeatureStandardizer.fit(train, start=0, end=2)
    transformed = normalizer.transform(test)

    assert torch.allclose(normalizer.mean, torch.tensor([[1.0]]))
    assert transformed.item() > 500.0


def test_mgrn_gamma_zero_hybrid_matches_esn_features() -> None:
    gen = torch.Generator().manual_seed(121)
    esn_states = torch.randn(2, 30, 5, generator=gen)
    mgrn_states = torch.randn(2, 30, 7, generator=gen)
    targets = torch.randn(2, 30, 1, generator=gen)

    esn_sel = select_readout([esn_states], targets, washout=4, alphas=(1e-4,), gammas=None)
    hybrid_sel = select_readout([esn_states, mgrn_states], targets, washout=4, alphas=(1e-4,), gammas=(0.0,))
    esn_pred = esn_sel.readout.predict(esn_sel.transform([esn_states]))
    hybrid_pred = hybrid_sel.readout.predict(hybrid_sel.transform([esn_states, mgrn_states]))

    assert torch.allclose(esn_pred, hybrid_pred, atol=1e-5, rtol=1e-5)
