"""Single local damped oscillatory grid reservoir module."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
import torch

from grid_reservoir.utils.math import TWO_PI, ensure_batched_sequence


@dataclass(frozen=True)
class OscillatoryGridConfig:
    """Configuration for a local bank of damped 2D oscillators."""

    input_dim: int
    num_oscillators: int = 16
    features_per_module: int = 32
    rho_values: Sequence[float] | None = None
    omega_values: Sequence[float] | None = None
    rho_min: float = 0.7
    rho_max: float = 0.995
    omega_min: float = 0.03
    omega_max: float = math.pi * 0.85
    input_scale: float = 0.8
    fourier_scale: float = 0.8
    include_raw_state: bool = True
    include_radius: bool = True
    include_phase: bool = False
    include_phase_sincos: bool = True
    include_fourier_features: bool = True
    noise_std: float = 0.0
    state_clip: float | None = 25.0
    seed: int = 0
    device: str = "cpu"
    dtype: torch.dtype = torch.float32


class OscillatoryGridReservoir:
    """A fixed local grid-like reservoir with damped oscillator states."""

    def __init__(self, config: OscillatoryGridConfig):
        self._validate(config)
        self.config = config
        self.device = torch.device(config.device)
        self.dtype = config.dtype
        self._generator = torch.Generator(device="cpu").manual_seed(config.seed)
        self.rho = self._init_values(config.rho_values, config.rho_min, config.rho_max, "rho")
        self.omega = self._init_values(config.omega_values, config.omega_min, config.omega_max, "omega")
        self.rotation = self._rotation(self.omega)
        self.input_coupling = self._init_input_coupling()
        self.feature_k = config.fourier_scale * self._randn((config.features_per_module, 2 * config.num_oscillators))
        self.feature_phase = TWO_PI * self._rand((config.features_per_module,))

    @property
    def input_dim(self) -> int:
        return self.config.input_dim

    @property
    def reservoir_dim(self) -> int:
        dim = 0
        if self.config.include_raw_state:
            dim += 2 * self.config.num_oscillators
        if self.config.include_radius:
            dim += self.config.num_oscillators
        if self.config.include_phase:
            dim += self.config.num_oscillators
        if self.config.include_phase_sincos:
            dim += 2 * self.config.num_oscillators
        if self.config.include_fourier_features:
            dim += 2 * self.config.features_per_module
        return dim

    def _validate(self, config: OscillatoryGridConfig) -> None:
        if config.num_oscillators <= 0:
            raise ValueError("num_oscillators must be positive")
        if config.rho_values is not None and len(config.rho_values) != config.num_oscillators:
            raise ValueError("rho_values must have length num_oscillators")
        if config.omega_values is not None and len(config.omega_values) != config.num_oscillators:
            raise ValueError("omega_values must have length num_oscillators")
        rhos = list(config.rho_values) if config.rho_values is not None else [config.rho_min, config.rho_max]
        if any(r <= 0.0 or r >= 1.0 for r in rhos):
            raise ValueError("rho values must be in (0, 1)")

    def _rand(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, generator=self._generator, dtype=self.dtype).to(self.device)

    def _randn(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=self._generator, dtype=self.dtype).to(self.device)

    def _init_values(
        self, explicit: Sequence[float] | None, low: float, high: float, name: str
    ) -> torch.Tensor:
        if explicit is not None:
            values = np.asarray(explicit, dtype=np.float64)
        else:
            if name == "rho":
                values = 1.0 - np.geomspace(1.0 - low, 1.0 - high, self.config.num_oscillators)
            else:
                values = np.geomspace(low, high, self.config.num_oscillators)
        return torch.tensor(values, dtype=self.dtype, device=self.device)

    @staticmethod
    def _rotation(omega: torch.Tensor) -> torch.Tensor:
        cos_w = torch.cos(omega)
        sin_w = torch.sin(omega)
        return torch.stack(
            [torch.stack([cos_w, -sin_w], dim=-1), torch.stack([sin_w, cos_w], dim=-1)],
            dim=-2,
        )

    def _init_input_coupling(self) -> torch.Tensor:
        scale = self.config.input_scale * torch.sqrt(1.0 - self.rho).view(-1, 1, 1)
        return scale * self._randn((self.config.num_oscillators, 2, self.config.input_dim))

    def reset_state(self, batch_size: int = 1) -> torch.Tensor:
        return torch.zeros(batch_size, self.config.num_oscillators, 2, dtype=self.dtype, device=self.device)

    def _step(self, state: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
        rotated = torch.einsum("oij,boj->boi", self.rotation, state)
        drive = torch.einsum("bq,oiq->boi", u_t, self.input_coupling)
        state = self.rho.view(1, -1, 1) * rotated + drive
        if self.config.noise_std > 0.0:
            state = state + self.config.noise_std * torch.randn_like(state)
        if self.config.state_clip is not None:
            state = torch.clamp(state, -self.config.state_clip, self.config.state_clip)
        return state

    def _features(self, state: torch.Tensor) -> torch.Tensor:
        flat = state.reshape(state.shape[0], -1)
        parts = []
        if self.config.include_raw_state:
            parts.append(flat)
        if self.config.include_radius:
            parts.append(torch.linalg.vector_norm(state, dim=-1))
        phase = torch.atan2(state[..., 1], state[..., 0])
        if self.config.include_phase:
            parts.append(phase)
        if self.config.include_phase_sincos:
            parts.extend([torch.sin(phase), torch.cos(phase)])
        if self.config.include_fourier_features:
            projected = flat @ self.feature_k.T + self.feature_phase
            parts.extend([torch.cos(projected), torch.sin(projected)])
        return torch.cat(parts, dim=-1)

    @torch.no_grad()
    def forward(
        self,
        inputs: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        return_last: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x = torch.as_tensor(inputs, dtype=self.dtype, device=self.device)
        x, unbatched = ensure_batched_sequence(x)
        state = self.reset_state(x.shape[0]) if initial_state is None else initial_state.to(self.device, self.dtype)
        outputs = []
        for t in range(x.shape[1]):
            state = self._step(state, x[:, t, :])
            outputs.append(self._features(state))
        states = torch.stack(outputs, dim=1)
        if unbatched:
            states = states.squeeze(0)
            state = state.squeeze(0)
        if return_last:
            return states, state
        return states

    __call__ = forward
