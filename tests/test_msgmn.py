from __future__ import annotations

import torch

from grid_reservoir.data import generate_path_integration, oracle_path_integration_predictions
from grid_reservoir.models import MSGMNConfig, MultiScaleGridMemoryNetwork
from grid_reservoir.training import circular_angle_rmse, select_group_readout


def _small_config(**kwargs) -> MSGMNConfig:
    params = {
        "input_dim": 2,
        "num_modules": 4,
        "oscillators_per_module": 5,
        "phase_dim": 2,
        "fourier_features_per_module": 6,
        "beat_features_per_pair": 3,
        "seed": 901,
    }
    params.update(kwargs)
    return MSGMNConfig(**params)


def test_msgmn_forward_shape_no_nans_and_seed() -> None:
    x = torch.randn(2, 18, 2)
    cfg = _small_config()
    a = MultiScaleGridMemoryNetwork(cfg)
    b = MultiScaleGridMemoryNetwork(cfg)

    states = a(x)

    assert states.shape == (2, 18, a.reservoir_dim)
    assert torch.isfinite(states).all()
    assert torch.allclose(states, b(x))


def test_msgmn_default_state_bounded_and_phase_wraps() -> None:
    x = 5.0 * torch.randn(2, 25, 2)
    model = MultiScaleGridMemoryNetwork(_small_config())
    states, (_, theta) = model.forward(x, return_last=True)

    assert float(states.abs().max().item()) < 100.0
    assert torch.all(theta >= 0.0)
    assert torch.all(theta < 2.0 * torch.pi)


def test_msgmn_feature_group_dimensions_match_config() -> None:
    model = MultiScaleGridMemoryNetwork(_small_config())

    total = sum(end - start for start, end in model.feature_group_slices.values())

    assert total == model.reservoir_dim
    assert set(model.feature_group_slices) == {"osc_raw", "osc_fourier", "phase_sincos", "phase_fourier", "beat"}


def test_msgmn_disabling_feature_groups_reduces_dimension() -> None:
    full = MultiScaleGridMemoryNetwork(_small_config())
    no_beat = MultiScaleGridMemoryNetwork(_small_config(include_cross_scale_beats=False))
    damped_only = MultiScaleGridMemoryNetwork(
        _small_config(include_phase_sincos=False, include_phase_fourier=False, include_cross_scale_beats=False)
    )

    assert no_beat.reservoir_dim < full.reservoir_dim
    assert "beat" not in no_beat.feature_group_slices
    assert damped_only.reservoir_dim < no_beat.reservoir_dim


def test_ridge_readout_works_with_msgmn_states() -> None:
    x = torch.randn(2, 35, 2)
    target = x[..., :1].roll(shifts=1, dims=1)
    model = MultiScaleGridMemoryNetwork(_small_config())
    states = model(x)

    selection = select_group_readout(
        states,
        target,
        model.feature_group_slices,
        washout=3,
        alphas=(1e-4,),
        sweep_group_weights=False,
    )
    pred = selection.readout.predict(selection.transform(states, model.feature_group_slices))

    assert pred.shape == target.shape
    assert torch.isfinite(pred).all()


def test_path_integration_oracle_is_near_zero_error() -> None:
    data = generate_path_integration(length=60, batch_size=2, dim=2, seed=902, target_mode="circular")
    pred = oracle_path_integration_predictions(data)

    assert torch.mean((pred - data.targets) ** 2).item() < 1e-10
    assert circular_angle_rmse(pred, data.metadata["positions"], washout=0) < 1e-5
