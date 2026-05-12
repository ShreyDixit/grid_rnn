"""Vanilla echo state network baseline."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from grid_rnn.utils.math import ensure_batched_sequence


@dataclass(frozen=True)
class ESNConfig:
    """Configuration for a fixed random echo state network."""

    input_dim: int
    reservoir_size: int = 128
    spectral_radius: float = 0.9
    leak_rate: float = 0.3
    input_scale: float = 0.5
    bias_scale: float = 0.1
    density: float = 0.1
    noise_std: float = 0.0
    seed: int = 0
    device: str = "cpu"
    dtype: torch.dtype = torch.float32


class EchoStateNetwork:
    """Fixed random recurrent reservoir with leaky tanh dynamics.

    Only the readout is trained. The recurrent matrix is scaled to the desired
    spectral radius, which is the standard ESN control knob for echo-state-like
    fading memory.
    """

    def __init__(self, config: ESNConfig):
        if not 0.0 < config.leak_rate <= 1.0:
            raise ValueError("leak_rate must be in (0, 1]")
        if not 0.0 < config.density <= 1.0:
            raise ValueError("density must be in (0, 1]")
        self.config = config
        self.device = torch.device(config.device)
        self.dtype = config.dtype
        self._generator = torch.Generator(device="cpu").manual_seed(config.seed)
        self.input_weights = self._init_input_weights()
        self.recurrent_weights = self._init_recurrent_weights()
        self.bias = self._randn((config.reservoir_size,)) * config.bias_scale

    @property
    def reservoir_dim(self) -> int:
        return self.config.reservoir_size

    @property
    def input_dim(self) -> int:
        return self.config.input_dim

    def _randn(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=self._generator, dtype=self.dtype).to(self.device)

    def _rand(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, generator=self._generator, dtype=self.dtype).to(self.device)

    def _init_input_weights(self) -> torch.Tensor:
        shape = (self.config.reservoir_size, self.config.input_dim)
        return self.config.input_scale * (2.0 * self._rand(shape) - 1.0)

    def _init_recurrent_weights(self) -> torch.Tensor:
        n = self.config.reservoir_size
        weights = self._randn((n, n))
        mask = (self._rand((n, n)) < self.config.density).to(self.dtype)
        weights = weights * mask
        radius = torch.linalg.eigvals(weights).abs().max().real
        if float(radius.item()) > 1e-8:
            weights = weights * (self.config.spectral_radius / radius)
        return weights

    def reset_state(self, batch_size: int = 1) -> torch.Tensor:
        """Return a zero initial hidden state."""

        return torch.zeros(batch_size, self.reservoir_dim, dtype=self.dtype, device=self.device)

    def _noise(self, state: torch.Tensor) -> torch.Tensor:
        if self.config.noise_std <= 0.0:
            return torch.zeros_like(state)
        if state.device.type == "cpu":
            return self.config.noise_std * torch.randn(
                state.shape,
                generator=self._generator,
                dtype=state.dtype,
                device=state.device,
            )
        return self.config.noise_std * torch.randn_like(state)

    @torch.no_grad()
    def forward(
        self,
        inputs: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        return_last: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the ESN over [T, input_dim] or [batch, T, input_dim] inputs."""

        x = torch.as_tensor(inputs, dtype=self.dtype, device=self.device)
        x, unbatched = ensure_batched_sequence(x)
        if x.shape[-1] != self.input_dim:
            raise ValueError(f"expected input_dim={self.input_dim}, got {x.shape[-1]}")
        batch_size, time_steps, _ = x.shape
        state = self.reset_state(batch_size) if initial_state is None else initial_state.to(self.device, self.dtype)
        states = []
        leak = self.config.leak_rate
        for t in range(time_steps):
            drive = x[:, t, :] @ self.input_weights.T
            recurrent = state @ self.recurrent_weights.T
            candidate = torch.tanh(drive + recurrent + self.bias)
            state = (1.0 - leak) * state + leak * candidate + self._noise(state)
            states.append(state)
        output = torch.stack(states, dim=1)
        if unbatched:
            output = output.squeeze(0)
            state = state.squeeze(0)
        if return_last:
            return output, state
        return output

    __call__ = forward
