"""Multi-Scale Grid Memory Network (MSGMN)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
import torch

from grid_reservoir.utils.math import TWO_PI, ensure_batched_sequence


@dataclass(frozen=True)
class MSGMNConfig:
    """Configuration for a pure grid-inspired recurrent reservoir.

    MSGMN combines two separate state types:
    damped oscillatory memory states for fading memory, and persistent toroidal
    phase states for path-integration-like latent tracking. Cross-scale beat
    features provide nonlinear module interactions without random recurrent
    all-to-all mixing.
    """

    input_dim: int
    num_modules: int = 8
    oscillators_per_module: int = 16
    phase_dim: int = 2
    rho_values: Sequence[float] | None = (0.70, 0.80, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999)
    omega_values: Sequence[float] | None = None
    omega_min: float = 0.005
    omega_max: float = 2.5
    grid_scales: Sequence[float] | None = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    input_scale: float = 0.8
    phase_input_scale: float = 0.18
    fourier_scale: float = 0.8
    include_raw_osc: bool = True
    include_radius: bool = True
    include_osc_sincos: bool = True
    include_phase_sincos: bool = True
    include_fourier_features: bool = True
    include_osc_fourier: bool = True
    include_phase_fourier: bool = True
    fourier_features_per_module: int = 32
    include_cross_scale_beats: bool = True
    beat_features_per_pair: int = 8
    recurrent_coupling: bool = False
    coupling_epsilon: float = 0.0
    coupling_mode: str = "adjacent"
    noise_std: float = 0.0
    state_clip: float | None = 50.0
    seed: int = 0
    device: str = "cpu"
    dtype: torch.dtype = torch.float32


class MultiScaleGridMemoryNetwork:
    """Damped memory + persistent phase grid reservoir with beat features."""

    def __init__(self, config: MSGMNConfig):
        self._validate(config)
        self.config = config
        self.device = torch.device(config.device)
        self.dtype = config.dtype
        self._generator = torch.Generator(device="cpu").manual_seed(config.seed)
        self.rho = self._init_rho()
        self.omega = self._init_omega()
        self.rotation = self._rotation(self.omega)
        self.grid_scales = self._init_grid_scales()
        self.osc_input = self._init_osc_input()
        self.phase_input = self._init_phase_input()
        self.osc_fourier_k = config.fourier_scale * self._randn(
            (config.num_modules, config.fourier_features_per_module, self.osc_state_dim)
        )
        self.osc_fourier_phase = TWO_PI * self._rand((config.num_modules, config.fourier_features_per_module))
        self.phase_fourier_k = self._randint(
            -3, 4, (config.num_modules, config.fourier_features_per_module, config.phase_dim)
        ).to(self.dtype)
        self.phase_fourier_k[self.phase_fourier_k == 0] = 1.0
        self.phase_fourier_phase = TWO_PI * self._rand((config.num_modules, config.fourier_features_per_module))
        self.beat_pairs = self._init_beat_pairs()
        pair_count = max(len(self.beat_pairs), 1)
        self.beat_k_left = self._randint(-3, 4, (pair_count, config.beat_features_per_pair, config.phase_dim)).to(self.dtype)
        self.beat_k_right = self._randint(-3, 4, (pair_count, config.beat_features_per_pair, config.phase_dim)).to(self.dtype)
        self.beat_k_left[self.beat_k_left == 0] = 1.0
        self.beat_k_right[self.beat_k_right == 0] = -1.0
        self.beat_phase = TWO_PI * self._rand((pair_count, config.beat_features_per_pair))
        self.coupling_weights = self._init_coupling_weights()
        self.feature_group_slices = self._build_feature_group_slices()

    @property
    def input_dim(self) -> int:
        return self.config.input_dim

    @property
    def osc_state_dim(self) -> int:
        return 2 * self.config.oscillators_per_module

    @property
    def reservoir_dim(self) -> int:
        return sum(stop - start for start, stop in self.feature_group_slices.values())

    def _validate(self, config: MSGMNConfig) -> None:
        if config.num_modules <= 0 or config.oscillators_per_module <= 0 or config.phase_dim <= 0:
            raise ValueError("module, oscillator, and phase dimensions must be positive")
        if config.rho_values is not None and len(config.rho_values) < config.num_modules:
            raise ValueError("rho_values must have at least num_modules entries or total oscillators entries")
        rhos = list(config.rho_values) if config.rho_values is not None else [0.7, 0.999]
        if any(r <= 0.0 or r >= 1.0 for r in rhos):
            raise ValueError("rho values must be in (0, 1)")
        if config.omega_values is not None and len(config.omega_values) not in {
            config.oscillators_per_module,
            config.num_modules * config.oscillators_per_module,
        }:
            raise ValueError("omega_values must have length oscillators_per_module or total oscillators")
        if config.coupling_mode != "adjacent":
            raise ValueError("MSGMN currently supports only adjacent structured coupling")

    def _rand(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, generator=self._generator, dtype=self.dtype).to(self.device)

    def _randn(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=self._generator, dtype=self.dtype).to(self.device)

    def _randint(self, low: int, high: int, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randint(low, high, shape, generator=self._generator, device=self.device)

    def _init_rho(self) -> torch.Tensor:
        cfg = self.config
        if cfg.rho_values is None:
            values = np.geomspace(0.70, 0.999, cfg.num_modules)
        else:
            values = np.asarray(cfg.rho_values, dtype=np.float64)
            if values.size not in {cfg.num_modules, cfg.num_modules * cfg.oscillators_per_module}:
                values = values[: cfg.num_modules]
        if values.size == cfg.num_modules:
            values = np.repeat(values[:, None], cfg.oscillators_per_module, axis=1)
        else:
            values = values.reshape(cfg.num_modules, cfg.oscillators_per_module)
        return torch.tensor(values, dtype=self.dtype, device=self.device)

    def _init_omega(self) -> torch.Tensor:
        cfg = self.config
        if cfg.omega_values is not None:
            values = np.asarray(cfg.omega_values, dtype=np.float64)
            if values.size == cfg.oscillators_per_module:
                values = np.tile(values[None, :], (cfg.num_modules, 1))
            else:
                values = values.reshape(cfg.num_modules, cfg.oscillators_per_module)
        else:
            base = np.geomspace(cfg.omega_min, cfg.omega_max, cfg.oscillators_per_module)
            module_jitter = np.geomspace(0.75, 1.25, cfg.num_modules)[:, None]
            values = module_jitter * base[None, :]
        return torch.tensor(values, dtype=self.dtype, device=self.device)

    def _init_grid_scales(self) -> torch.Tensor:
        cfg = self.config
        if cfg.grid_scales is None:
            values = np.geomspace(0.25, 8.0, cfg.num_modules)
        else:
            raw = np.asarray(cfg.grid_scales, dtype=np.float64)
            repeats = int(math.ceil(cfg.num_modules / raw.size))
            values = np.tile(raw, repeats)[: cfg.num_modules]
        return torch.tensor(values, dtype=self.dtype, device=self.device)

    @staticmethod
    def _rotation(omega: torch.Tensor) -> torch.Tensor:
        cos_w = torch.cos(omega)
        sin_w = torch.sin(omega)
        return torch.stack(
            [torch.stack([cos_w, -sin_w], dim=-1), torch.stack([sin_w, cos_w], dim=-1)],
            dim=-2,
        )

    def _init_osc_input(self) -> torch.Tensor:
        scale = self.config.input_scale * torch.sqrt(1.0 - self.rho).unsqueeze(-1).unsqueeze(-1)
        return scale * self._randn(
            (self.config.num_modules, self.config.oscillators_per_module, 2, self.config.input_dim)
        )

    def _init_phase_input(self) -> torch.Tensor:
        raw = self._randn((self.config.num_modules, self.config.phase_dim, self.config.input_dim))
        norm = torch.linalg.vector_norm(raw, dim=-1, keepdim=True).clamp_min(1e-6)
        return self.config.phase_input_scale * raw / norm

    def _init_beat_pairs(self) -> list[tuple[int, int]]:
        if not self.config.include_cross_scale_beats or self.config.num_modules < 2:
            return []
        return [(idx, idx + 1) for idx in range(self.config.num_modules - 1)]

    def _init_coupling_weights(self) -> torch.Tensor | None:
        if not self.config.recurrent_coupling or self.config.coupling_epsilon == 0.0:
            return None
        m, d = self.config.num_modules, self.osc_state_dim
        weights = self._randn((m, m, d, d)) / math.sqrt(d)
        mask = torch.zeros((m, m), dtype=self.dtype, device=self.device)
        for idx in range(m):
            if idx > 0:
                mask[idx, idx - 1] = 1.0
            if idx < m - 1:
                mask[idx, idx + 1] = 1.0
        return weights * mask.view(m, m, 1, 1)

    def _build_feature_group_slices(self) -> dict[str, tuple[int, int]]:
        cfg = self.config
        cursor = 0
        groups: dict[str, tuple[int, int]] = {}

        def add(name: str, size: int) -> None:
            nonlocal cursor
            if size > 0:
                groups[name] = (cursor, cursor + size)
                cursor += size

        osc_raw = 0
        if cfg.include_raw_osc:
            osc_raw += cfg.num_modules * self.osc_state_dim
        if cfg.include_radius:
            osc_raw += cfg.num_modules * cfg.oscillators_per_module
        if cfg.include_osc_sincos:
            osc_raw += 2 * cfg.num_modules * self.osc_state_dim
        add("osc_raw", osc_raw)
        add(
            "osc_fourier",
            2 * cfg.num_modules * cfg.fourier_features_per_module
            if cfg.include_fourier_features and cfg.include_osc_fourier
            else 0,
        )
        add("phase_sincos", 2 * cfg.num_modules * cfg.phase_dim if cfg.include_phase_sincos else 0)
        add(
            "phase_fourier",
            2 * cfg.num_modules * cfg.fourier_features_per_module
            if cfg.include_fourier_features and cfg.include_phase_fourier
            else 0,
        )
        beat_dim = 0
        if cfg.include_cross_scale_beats:
            beat_dim = len(self.beat_pairs) * (2 * cfg.phase_dim + 2 * cfg.beat_features_per_pair)
        add("beat", beat_dim)
        return groups

    def reset_osc_state(self, batch_size: int = 1) -> torch.Tensor:
        return torch.zeros(
            batch_size,
            self.config.num_modules,
            self.config.oscillators_per_module,
            2,
            dtype=self.dtype,
            device=self.device,
        )

    def reset_phase_state(self, batch_size: int = 1) -> torch.Tensor:
        return torch.zeros(batch_size, self.config.num_modules, self.config.phase_dim, dtype=self.dtype, device=self.device)

    def _coupling_drive(self, z: torch.Tensor) -> torch.Tensor:
        if self.coupling_weights is None:
            return torch.zeros_like(z)
        flat = torch.tanh(z.reshape(z.shape[0], self.config.num_modules, self.osc_state_dim))
        drive = torch.einsum("bni,mnoi->bmo", flat, self.coupling_weights)
        return drive.reshape_as(z)

    def _step(self, z: torch.Tensor, theta: torch.Tensor, u_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rotated = torch.einsum("moij,bmoj->bmoi", self.rotation, z)
        osc_drive = torch.einsum("bq,moiq->bmoi", u_t, self.osc_input)
        z = self.rho.unsqueeze(-1) * rotated + osc_drive
        if self.config.recurrent_coupling and self.config.coupling_epsilon != 0.0:
            z = z + self.config.coupling_epsilon * self._coupling_drive(z)
        if self.config.noise_std > 0.0:
            z = z + self.config.noise_std * torch.randn_like(z)
        if self.config.state_clip is not None:
            z = torch.clamp(z, -self.config.state_clip, self.config.state_clip)
        phase_delta = torch.einsum("bq,mpq->bmp", u_t, self.phase_input)
        theta = torch.remainder(theta + self.grid_scales.view(1, -1, 1) * phase_delta, TWO_PI)
        return z, theta

    def _features(self, z: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        b = z.shape[0]
        groups: dict[str, torch.Tensor] = {}
        flat_z = z.reshape(b, self.config.num_modules, self.osc_state_dim)
        osc_parts = []
        if self.config.include_raw_osc:
            osc_parts.append(flat_z)
        if self.config.include_radius:
            osc_parts.append(torch.linalg.vector_norm(z, dim=-1))
        if self.config.include_osc_sincos:
            osc_parts.extend([torch.sin(flat_z), torch.cos(flat_z)])
        if osc_parts:
            groups["osc_raw"] = torch.cat([part.reshape(b, -1) for part in osc_parts], dim=-1)
        if self.config.include_fourier_features and self.config.include_osc_fourier:
            osc_proj = torch.einsum("bmi,mfi->bmf", flat_z, self.osc_fourier_k) + self.osc_fourier_phase.unsqueeze(0)
            groups["osc_fourier"] = torch.cat([torch.cos(osc_proj).reshape(b, -1), torch.sin(osc_proj).reshape(b, -1)], dim=-1)
        if self.config.include_phase_sincos:
            groups["phase_sincos"] = torch.cat([torch.cos(theta).reshape(b, -1), torch.sin(theta).reshape(b, -1)], dim=-1)
        if self.config.include_fourier_features and self.config.include_phase_fourier:
            phase_proj = torch.einsum("bmp,mfp->bmf", theta, self.phase_fourier_k) + self.phase_fourier_phase.unsqueeze(0)
            groups["phase_fourier"] = torch.cat(
                [torch.cos(phase_proj).reshape(b, -1), torch.sin(phase_proj).reshape(b, -1)], dim=-1
            )
        if self.config.include_cross_scale_beats and self.beat_pairs:
            beat_parts = []
            for pair_idx, (left, right) in enumerate(self.beat_pairs):
                diff = theta[:, left, :] - theta[:, right, :]
                beat_parts.extend([torch.cos(diff), torch.sin(diff)])
                mixed = (
                    torch.einsum("bp,fp->bf", theta[:, left, :], self.beat_k_left[pair_idx])
                    + torch.einsum("bp,fp->bf", theta[:, right, :], self.beat_k_right[pair_idx])
                    + self.beat_phase[pair_idx].unsqueeze(0)
                )
                beat_parts.extend([torch.cos(mixed), torch.sin(mixed)])
            groups["beat"] = torch.cat([part.reshape(b, -1) for part in beat_parts], dim=-1)
        ordered = [groups[name] for name in self.feature_group_slices if name in groups]
        return torch.cat(ordered, dim=-1)

    @torch.no_grad()
    def forward(
        self,
        inputs: torch.Tensor,
        initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_last: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        x = torch.as_tensor(inputs, dtype=self.dtype, device=self.device)
        x, unbatched = ensure_batched_sequence(x)
        if x.shape[-1] != self.input_dim:
            raise ValueError(f"expected input_dim={self.input_dim}, got {x.shape[-1]}")
        if initial_state is None:
            z = self.reset_osc_state(x.shape[0])
            theta = self.reset_phase_state(x.shape[0])
        else:
            z, theta = initial_state
            z = z.to(self.device, self.dtype)
            theta = theta.to(self.device, self.dtype)
        outputs = []
        for t in range(x.shape[1]):
            z, theta = self._step(z, theta, x[:, t, :])
            outputs.append(self._features(z, theta))
        states = torch.stack(outputs, dim=1)
        if unbatched:
            states = states.squeeze(0)
            z = z.squeeze(0)
            theta = theta.squeeze(0)
        if return_last:
            return states, (z, theta)
        return states

    __call__ = forward
