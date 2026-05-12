"""NARMA reservoir-computing benchmarks."""

from __future__ import annotations

import torch

from grid_rnn.data.synthetic import SequenceDataset


def generate_narma(
    order: int,
    length: int,
    batch_size: int = 1,
    seed: int = 0,
) -> SequenceDataset:
    """Generate standard NARMA-N input/output sequences.

    The nonlinear autoregressive moving-average task is widely used for echo
    state networks because it combines fading memory and nonlinear mixing.
    """

    if order <= 1:
        raise ValueError("order must be greater than 1")
    if length <= order + 1:
        raise ValueError("length must be larger than order + 1")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    u = 0.5 * torch.rand(batch_size, length, 1, generator=gen)
    y = torch.zeros(batch_size, length, 1)
    if order <= 10:
        autoreg, nonlinear, input_gain, bias = 0.3, 0.05, 1.5, 0.1
    else:
        # The long-order NARMA variants commonly use a smaller nonlinear
        # coefficient; reusing the NARMA-10 coefficient can diverge for N=30.
        autoreg, nonlinear, input_gain, bias = 0.2, 0.004, 1.5, 0.001
    for t in range(order - 1, length - 1):
        history = y[:, t - order + 1 : t + 1, 0].sum(dim=1, keepdim=True)
        y[:, t + 1, :] = (
            autoreg * y[:, t, :]
            + nonlinear * y[:, t, :] * history
            + input_gain * u[:, t - order + 1, :] * u[:, t, :]
            + bias
        )
    return SequenceDataset(
        inputs=u.float(),
        targets=y.float(),
        name=f"narma_{order}",
        metadata={"order": order},
    )
