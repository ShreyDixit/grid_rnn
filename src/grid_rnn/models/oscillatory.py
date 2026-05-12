"""Damped oscillatory grid reservoir."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
import torch

from grid_rnn.utils.math import TWO_PI, ensure_batched_sequence


@dataclass(frozen=True)
class OscillatoryGridConfig:
    """Configuration for a fading-memory oscillatory grid branch.

    Each module is a damped 2D oscillator:

        z[t+1] = rho_m R(omega_m) z[t] + B_m u[t]

    with rho_m < 1. The raw oscillator state is deliberately exposed in the
    reservoir features, because it carries signed fading-memory traces that
    phase-only modulo features tend to discard.
    """

    input_dim: int
    num_modules: int = 6
    features_per_module: int = 16
    rho_values: Sequence[float] | None = None
    omega_values: Sequence[float] | None = None
    rho_min: float = 0.7
    rho_max: float = 0.995
    omega_min: float = 0.03
    omega_max: float = math.pi * 0.85
    input_scale: float = 0.35
    feature_frequency_scale: float = 1.0
    include_raw_state: bool = True
    include_radius: bool = True
    include_fourier_features: bool = True
    noise_std: float = 0.0
    state_clip: float | None = 25.0
    seed: int = 0
    device: str = "cpu"
    dtype: torch.dtype = torch.float32


class OscillatoryGridReservoir:
    """Fixed bank of damped 2D oscillators with grid-like nonlinear features."""

    def __init__(self, config: OscillatoryGridConfig):
        self._validate_config(config)
        self.config = config
        self.device = torch.device(config.device)
        self.dtype = config.dtype
        self._generator = torch.Generator(device="cpu").manual_seed(config.seed)
        self.rho = self._init_rho()
        self.omega = self._init_omega()
        self.rotation = self._init_rotation()
        self.input_coupling = self._init_input_coupling()
        self.feature_k, self.feature_phase = self._init_fourier_features()

    @property
    def input_dim(self) -> int:
        return self.config.input_dim

    @property
    def reservoir_dim(self) -> int:
        per_module = 0
        if self.config.include_raw_state:
            per_module += 2
        if self.config.include_radius:
            per_module += 1
        if self.config.include_fourier_features:
            per_module += 2 * self.config.features_per_module
        return self.config.num_modules * per_module

    def _validate_config(self, config: OscillatoryGridConfig) -> None:
        if config.num_modules <= 0:
            raise ValueError("num_modules must be positive")
        if config.features_per_module <= 0:
            raise ValueError("features_per_module must be positive")
        if not (config.include_raw_state or config.include_radius or config.include_fourier_features):
            raise ValueError("at least one feature family must be enabled")
        if config.rho_values is not None and len(config.rho_values) != config.num_modules:
            raise ValueError("rho_values must have length num_modules")
        if config.omega_values is not None and len(config.omega_values) != config.num_modules:
            raise ValueError("omega_values must have length num_modules")
        rho_candidates = list(config.rho_values) if config.rho_values is not None else [config.rho_min, config.rho_max]
        if any(r <= 0.0 or r >= 1.0 for r in rho_candidates):
            raise ValueError("all rho values must be in (0, 1)")
        if config.omega_min <= 0.0 or config.omega_max <= config.omega_min:
            raise ValueError("omega range must be positive and increasing")

    def _rand(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, generator=self._generator, dtype=self.dtype).to(self.device)

    def _randn(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=self._generator, dtype=self.dtype).to(self.device)

    def _init_rho(self) -> torch.Tensor:
        if self.config.rho_values is not None:
            values = np.asarray(self.config.rho_values, dtype=np.float64)
        else:
            decay = np.geomspace(
                1.0 - self.config.rho_min,
                1.0 - self.config.rho_max,
                num=self.config.num_modules,
            )
            values = 1.0 - decay
        return torch.tensor(values, dtype=self.dtype, device=self.device)

    def _init_omega(self) -> torch.Tensor:
        if self.config.omega_values is not None:
            values = np.asarray(self.config.omega_values, dtype=np.float64)
        else:
            values = np.geomspace(self.config.omega_min, self.config.omega_max, num=self.config.num_modules)
        jitter = 0.9 + 0.2 * self._rand((self.config.num_modules,)).cpu().numpy()
        return torch.tensor(values * jitter, dtype=self.dtype, device=self.device)

    def _init_rotation(self) -> torch.Tensor:
        cos_w = torch.cos(self.omega)
        sin_w = torch.sin(self.omega)
        rows = [
            torch.stack([cos_w, -sin_w], dim=-1),
            torch.stack([sin_w, cos_w], dim=-1),
        ]
        return torch.stack(rows, dim=-2)

    def _init_input_coupling(self) -> torch.Tensor:
        shape = (self.config.num_modules, 2, self.config.input_dim)
        # Slower oscillators get slightly weaker input so their long memory is
        # not immediately overwritten by each new sample.
        scale = self.config.input_scale * torch.sqrt(1.0 - self.rho).view(-1, 1, 1)
        return scale * self._randn(shape)

    def _init_fourier_features(self) -> tuple[torch.Tensor, torch.Tensor]:
        k = self.config.feature_frequency_scale * self._randn(
            (self.config.num_modules, self.config.features_per_module, 2)
        )
        phase = TWO_PI * self._rand((self.config.num_modules, self.config.features_per_module))
        return k, phase

    def reset_state(self, batch_size: int = 1) -> torch.Tensor:
        """Return zero oscillator state [batch, modules, 2]."""

        return torch.zeros(batch_size, self.config.num_modules, 2, dtype=self.dtype, device=self.device)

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

    def _step(self, state: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
        rotated = torch.einsum("mij,bmj->bmi", self.rotation, state)
        drive = torch.einsum("bq,miq->bmi", u_t, self.input_coupling)
        state = self.rho.view(1, -1, 1) * rotated + drive + self._noise(state)
        if self.config.state_clip is not None:
            state = torch.clamp(state, -self.config.state_clip, self.config.state_clip)
        return state

    def _features(self, state: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.config.include_raw_state:
            parts.append(state)
        if self.config.include_radius:
            parts.append(torch.linalg.vector_norm(state, dim=-1, keepdim=True))
        if self.config.include_fourier_features:
            projected = torch.einsum("bmq,mfq->bmf", state, self.feature_k) + self.feature_phase.unsqueeze(0)
            parts.extend([torch.cos(projected), torch.sin(projected)])
        return torch.cat([part.reshape(state.shape[0], -1) for part in parts], dim=-1)

    @torch.no_grad()
    def forward(
        self,
        inputs: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        return_last: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the oscillator reservoir over [T, D] or [B, T, D] inputs."""

        x = torch.as_tensor(inputs, dtype=self.dtype, device=self.device)
        x, unbatched = ensure_batched_sequence(x)
        if x.shape[-1] != self.input_dim:
            raise ValueError(f"expected input_dim={self.input_dim}, got {x.shape[-1]}")
        batch_size, time_steps, _ = x.shape
        state = self.reset_state(batch_size) if initial_state is None else initial_state.to(self.device, self.dtype)
        states = []
        for t in range(time_steps):
            state = self._step(state, x[:, t, :])
            states.append(self._features(state))
        output = torch.stack(states, dim=1)
        if unbatched:
            output = output.squeeze(0)
            state = state.squeeze(0)
        if return_last:
            return output, state
        return output

    __call__ = forward
