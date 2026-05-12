"""Grid-cell-inspired toroidal reservoir network."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
import torch

from grid_rnn.utils.math import TWO_PI, circular_lerp, ensure_batched_sequence, wrap_to_2pi


@dataclass(frozen=True)
class GCRNConfig:
    """Configuration for a GridCell Reservoir Network.

    The hidden state is organized as grid modules with phase coordinates on a
    torus. Reservoir features are Fourier/grid-cell-like functions of those
    phases. Reservoir parameters are fixed by default; only the readout is
    trained in the main no-BPTT setting.
    """

    input_dim: int
    num_modules: int = 4
    phase_dim: int = 2
    features_per_module: int = 24
    leak_rate: float | Sequence[float] = 0.45
    damping: float | Sequence[float] = 0.01
    input_coupling_scale: float = 0.35
    frequency_scale: float = 1.0
    module_scale_min: float = 1.0
    module_scale_max: float = 6.0
    grid_feature_order: int = 4
    grid_components: int = 3
    grid_beta: float = 1.2
    include_fourier_features: bool = True
    include_grid_features: bool = True
    include_phase_features: bool = True
    sparse_mixing: bool = False
    mixing_density: float = 0.1
    mixing_strength: float = 0.05
    noise_std: float = 0.0
    seed: int = 0
    device: str = "cpu"
    dtype: torch.dtype = torch.float32


class GridCellReservoirNetwork:
    """Fixed toroidal reservoir with grid-cell-like feature expansion.

    The phase update uses angular interpolation instead of invalid linear
    interpolation across the circle branch cut. A small damping term pulls
    phases toward module-specific home phases. That contraction is deliberately
    weak: it gives an echo-state-like fading memory mechanism while preserving
    long-lived quasi-periodic structure.
    """

    def __init__(self, config: GCRNConfig):
        self._validate_config(config)
        self.config = config
        self.device = torch.device(config.device)
        self.dtype = config.dtype
        self._generator = torch.Generator(device="cpu").manual_seed(config.seed)
        self.module_scales = self._init_module_scales()
        self.leak_rates = self._expand_module_value(config.leak_rate, "leak_rate")
        self.damping = self._expand_module_value(config.damping, "damping")
        self.home_phase = TWO_PI * self._rand((config.num_modules, config.phase_dim))
        self.omega = self._init_omega()
        self.input_coupling = self._init_input_coupling()
        self.fourier_k, self.fourier_phase = self._init_fourier_features()
        self.grid_k, self.grid_phase = self._init_grid_features()
        self.mixing_weights = self._init_mixing_weights()

    @property
    def input_dim(self) -> int:
        return self.config.input_dim

    @property
    def reservoir_dim(self) -> int:
        per_module = 0
        if self.config.include_fourier_features:
            per_module += 2 * self.config.features_per_module
        if self.config.include_grid_features:
            per_module += self.config.features_per_module
        if self.config.include_phase_features:
            per_module += 2 * self.config.phase_dim
        return self.config.num_modules * per_module

    def _validate_config(self, config: GCRNConfig) -> None:
        if config.num_modules <= 0:
            raise ValueError("num_modules must be positive")
        if config.phase_dim <= 0:
            raise ValueError("phase_dim must be positive")
        if config.features_per_module <= 0:
            raise ValueError("features_per_module must be positive")
        if not (config.include_fourier_features or config.include_grid_features or config.include_phase_features):
            raise ValueError("at least one feature family must be enabled")
        if config.grid_components <= 0:
            raise ValueError("grid_components must be positive")
        if config.grid_feature_order <= 0:
            raise ValueError("grid_feature_order must be positive")
        if not 0.0 <= config.mixing_density <= 1.0:
            raise ValueError("mixing_density must be in [0, 1]")

    def _rand(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, generator=self._generator, dtype=self.dtype).to(self.device)

    def _randn(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=self._generator, dtype=self.dtype).to(self.device)

    def _randint(self, low: int, high: int, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randint(low, high, shape, generator=self._generator, device=self.device)

    def _expand_module_value(self, value: float | Sequence[float], name: str) -> torch.Tensor:
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            if len(value) != self.config.num_modules:
                raise ValueError(f"{name} sequence must have length num_modules")
            tensor = torch.tensor(value, dtype=self.dtype, device=self.device)
        else:
            tensor = torch.full((self.config.num_modules,), float(value), dtype=self.dtype, device=self.device)
        if torch.any(tensor < 0.0) or torch.any(tensor > 1.0):
            raise ValueError(f"{name} values must be in [0, 1]")
        return tensor

    def _init_module_scales(self) -> torch.Tensor:
        scales = np.geomspace(
            self.config.module_scale_min,
            self.config.module_scale_max,
            num=self.config.num_modules,
        )
        return torch.tensor(scales, dtype=self.dtype, device=self.device)

    def _init_omega(self) -> torch.Tensor:
        base = TWO_PI / (24.0 * self.module_scales[:, None])
        jitter = 0.75 + 0.5 * self._rand((self.config.num_modules, self.config.phase_dim))
        signs = torch.where(
            self._rand((self.config.num_modules, self.config.phase_dim)) < 0.5,
            -torch.ones((), dtype=self.dtype, device=self.device),
            torch.ones((), dtype=self.dtype, device=self.device),
        )
        return self.config.frequency_scale * signs * base * jitter

    def _init_input_coupling(self) -> torch.Tensor:
        shape = (self.config.num_modules, self.config.phase_dim, self.config.input_dim)
        scaled = self._randn(shape) / torch.sqrt(self.module_scales[:, None, None])
        return self.config.input_coupling_scale * scaled

    def _init_fourier_features(self) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (self.config.num_modules, self.config.features_per_module, self.config.phase_dim)
        magnitudes = self._randint(1, self.config.grid_feature_order + 1, shape).to(self.dtype)
        signs = torch.where(self._rand(shape) < 0.5, -torch.ones((), device=self.device), torch.ones((), device=self.device))
        k = magnitudes * signs.to(self.dtype)
        phase = TWO_PI * self._rand((self.config.num_modules, self.config.features_per_module))
        return k, phase

    def _init_grid_features(self) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (
            self.config.num_modules,
            self.config.features_per_module,
            self.config.grid_components,
            self.config.phase_dim,
        )
        magnitudes = self._randint(1, self.config.grid_feature_order + 1, shape).to(self.dtype)
        signs = torch.where(self._rand(shape) < 0.5, -torch.ones((), device=self.device), torch.ones((), device=self.device))
        k = magnitudes * signs.to(self.dtype)
        phase = TWO_PI * self._rand(
            (self.config.num_modules, self.config.features_per_module, self.config.grid_components)
        )
        return k, phase

    def _init_mixing_weights(self) -> torch.Tensor | None:
        if not self.config.sparse_mixing or self.config.mixing_strength == 0.0:
            return None
        total_phase = self.config.num_modules * self.config.phase_dim
        weights = self._randn((total_phase, 2 * total_phase)) / math.sqrt(max(total_phase, 1))
        mask = (self._rand((total_phase, 2 * total_phase)) < self.config.mixing_density).to(self.dtype)
        return self.config.mixing_strength * weights * mask

    def reset_state(self, batch_size: int = 1) -> torch.Tensor:
        """Return phase state [batch, modules, phase_dim]."""

        return self.home_phase.unsqueeze(0).expand(batch_size, -1, -1).clone()

    def _phase_noise(self, theta: torch.Tensor) -> torch.Tensor:
        if self.config.noise_std <= 0.0:
            return torch.zeros_like(theta)
        if theta.device.type == "cpu":
            return self.config.noise_std * torch.randn(
                theta.shape,
                generator=self._generator,
                dtype=theta.dtype,
                device=theta.device,
            )
        return self.config.noise_std * torch.randn_like(theta)

    def _mixing_drive(self, theta: torch.Tensor) -> torch.Tensor:
        if self.mixing_weights is None:
            return torch.zeros_like(theta)
        flat = theta.reshape(theta.shape[0], -1)
        basis = torch.cat([torch.sin(flat), torch.cos(flat)], dim=-1)
        mixed = basis @ self.mixing_weights.T
        return mixed.reshape(theta.shape[0], self.config.num_modules, self.config.phase_dim)

    def _step(self, theta: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
        input_drive = torch.einsum("bq,mpq->bmp", u_t, self.input_coupling)
        drive = self.omega.unsqueeze(0) + input_drive + self._mixing_drive(theta)
        proposal = wrap_to_2pi(theta + drive)
        leak = self.leak_rates.view(1, self.config.num_modules, 1)
        damp = self.damping.view(1, self.config.num_modules, 1)
        theta = circular_lerp(theta, proposal, leak)
        theta = circular_lerp(theta, self.home_phase.unsqueeze(0), damp)
        return wrap_to_2pi(theta + self._phase_noise(theta))

    def _features(self, theta: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.config.include_fourier_features:
            projected = torch.einsum("bmp,mfp->bmf", theta, self.fourier_k) + self.fourier_phase.unsqueeze(0)
            parts.extend([torch.cos(projected), torch.sin(projected)])
        if self.config.include_grid_features:
            projected = torch.einsum("bmp,mfgp->bmfg", theta, self.grid_k) + self.grid_phase.unsqueeze(0)
            grid = torch.exp(self.config.grid_beta * (torch.cos(projected).mean(dim=-1) - 1.0))
            parts.append(grid)
        if self.config.include_phase_features:
            parts.extend([torch.cos(theta), torch.sin(theta)])
        return torch.cat([p.reshape(theta.shape[0], -1) for p in parts], dim=-1)

    @torch.no_grad()
    def forward(
        self,
        inputs: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        return_last: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the GCRN over [T, input_dim] or [batch, T, input_dim] inputs."""

        x = torch.as_tensor(inputs, dtype=self.dtype, device=self.device)
        x, unbatched = ensure_batched_sequence(x)
        if x.shape[-1] != self.input_dim:
            raise ValueError(f"expected input_dim={self.input_dim}, got {x.shape[-1]}")
        batch_size, time_steps, _ = x.shape
        theta = self.reset_state(batch_size) if initial_state is None else initial_state.to(self.device, self.dtype)
        states = []
        for t in range(time_steps):
            theta = self._step(theta, x[:, t, :])
            states.append(self._features(theta))
        output = torch.stack(states, dim=1)
        if unbatched:
            output = output.squeeze(0)
            theta = theta.squeeze(0)
        if return_last:
            return output, theta
        return output

    __call__ = forward


class TrainableGCRNVariant(torch.nn.Module):
    """Experimental BPTT comparison model with trainable grid dynamics.

    This class is intentionally separate from the fixed-reservoir GCRN. It can
    be used to compare against a variant where omega, input coupling, and the
    readout are optimized through a truncated unroll.
    """

    def __init__(self, config: GCRNConfig, output_dim: int):
        super().__init__()
        base = GridCellReservoirNetwork(config)
        self.config = config
        self.register_buffer("home_phase", base.home_phase)
        self.register_buffer("leak_rates", base.leak_rates)
        self.register_buffer("damping", base.damping)
        self.register_buffer("fourier_k", base.fourier_k)
        self.register_buffer("fourier_phase", base.fourier_phase)
        self.register_buffer("grid_k", base.grid_k)
        self.register_buffer("grid_phase", base.grid_phase)
        self.omega = torch.nn.Parameter(base.omega.clone())
        self.input_coupling = torch.nn.Parameter(base.input_coupling.clone())
        self.readout = torch.nn.Linear(base.reservoir_dim, output_dim)

    @property
    def reservoir_dim(self) -> int:
        per_module = 0
        if self.config.include_fourier_features:
            per_module += 2 * self.config.features_per_module
        if self.config.include_grid_features:
            per_module += self.config.features_per_module
        if self.config.include_phase_features:
            per_module += 2 * self.config.phase_dim
        return self.config.num_modules * per_module

    def _features(self, theta: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.config.include_fourier_features:
            projected = torch.einsum("bmp,mfp->bmf", theta, self.fourier_k) + self.fourier_phase.unsqueeze(0)
            parts.extend([torch.cos(projected), torch.sin(projected)])
        if self.config.include_grid_features:
            projected = torch.einsum("bmp,mfgp->bmfg", theta, self.grid_k) + self.grid_phase.unsqueeze(0)
            parts.append(torch.exp(self.config.grid_beta * (torch.cos(projected).mean(dim=-1) - 1.0)))
        if self.config.include_phase_features:
            parts.extend([torch.cos(theta), torch.sin(theta)])
        return torch.cat([p.reshape(theta.shape[0], -1) for p in parts], dim=-1)

    def forward(self, inputs: torch.Tensor, truncation: int | None = None) -> torch.Tensor:
        x, unbatched = ensure_batched_sequence(inputs)
        batch_size, time_steps, _ = x.shape
        theta = self.home_phase.unsqueeze(0).expand(batch_size, -1, -1).clone()
        outputs = []
        for t in range(time_steps):
            if truncation is not None and truncation > 0 and t > 0 and t % truncation == 0:
                theta = theta.detach()
            drive = self.omega.unsqueeze(0) + torch.einsum("bq,mpq->bmp", x[:, t, :], self.input_coupling)
            proposal = wrap_to_2pi(theta + drive)
            theta = circular_lerp(theta, proposal, self.leak_rates.view(1, self.config.num_modules, 1))
            theta = circular_lerp(theta, self.home_phase.unsqueeze(0), self.damping.view(1, self.config.num_modules, 1))
            features = self._features(theta)
            outputs.append(self.readout(features))
        y = torch.stack(outputs, dim=1)
        return y.squeeze(0) if unbatched else y
