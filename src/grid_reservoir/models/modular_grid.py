"""Modular Grid Reservoir Network (MGRN)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
import torch

from grid_reservoir.utils.math import TWO_PI, ensure_batched_sequence


@dataclass(frozen=True)
class MGRNConfig:
    """Configuration for a sparse-coupled modular oscillatory reservoir."""

    input_dim: int
    num_modules: int = 4
    oscillators_per_module: int = 8
    features_per_module: int = 16
    rho_values: Sequence[float] | None = None
    omega_values: Sequence[float] | None = None
    rho_min: float = 0.7
    rho_max: float = 0.995
    omega_min: float = 0.03
    omega_max: float = math.pi * 0.85
    input_scale: float = 0.8
    fourier_scale: float = 0.8
    coupling_strength: float = 0.01
    coupling_topology: str = "adjacent_plus_random"
    coupling_density: float = 0.15
    coupling_activation: str = "tanh"
    ring_bidirectional: bool = True
    hub_dim: int = 8
    hub_decay: float = 0.9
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


class ModularGridReservoir:
    """Weakly coupled grid-like modules built from damped 2D oscillators.

    Each local module has fading-memory oscillator dynamics. Sparse fixed
    inter-module connections mix module states without training recurrent
    weights. The readout sees the concatenated module features.
    """

    def __init__(self, config: MGRNConfig):
        self._validate(config)
        self.config = config
        self.device = torch.device(config.device)
        self.dtype = config.dtype
        self._generator = torch.Generator(device="cpu").manual_seed(config.seed)
        self.rho = self._init_rho()
        self.omega = self._init_omega()
        self.rotation = self._rotation(self.omega)
        self.input_coupling = self._init_input_coupling()
        self.adjacency = self._init_adjacency()
        self.coupling_weights = self._init_coupling_weights()
        self.hub_in, self.hub_out = self._init_hub_weights()
        self.feature_k = config.fourier_scale * self._randn(
            (config.num_modules, config.features_per_module, 2 * config.oscillators_per_module)
        )
        self.feature_phase = TWO_PI * self._rand((config.num_modules, config.features_per_module))

    @property
    def input_dim(self) -> int:
        return self.config.input_dim

    @property
    def module_state_dim(self) -> int:
        return 2 * self.config.oscillators_per_module

    @property
    def module_feature_dim(self) -> int:
        dim = 0
        if self.config.include_raw_state:
            dim += self.module_state_dim
        if self.config.include_radius:
            dim += self.config.oscillators_per_module
        if self.config.include_phase:
            dim += self.config.oscillators_per_module
        if self.config.include_phase_sincos:
            dim += 2 * self.config.oscillators_per_module
        if self.config.include_fourier_features:
            dim += 2 * self.config.features_per_module
        return dim

    @property
    def reservoir_dim(self) -> int:
        dim = self.config.num_modules * self.module_feature_dim
        if self.config.coupling_topology == "hub":
            dim += self.config.hub_dim
        return dim

    @property
    def max_rho(self) -> float:
        return float(self.rho.max().item())

    def _validate(self, config: MGRNConfig) -> None:
        if config.num_modules <= 0 or config.oscillators_per_module <= 0:
            raise ValueError("num_modules and oscillators_per_module must be positive")
        if config.coupling_topology not in {"none", "adjacent", "ring", "random_sparse", "adjacent_plus_random", "hub"}:
            raise ValueError("unknown coupling topology")
        if config.rho_values is not None and len(config.rho_values) not in {
            config.oscillators_per_module,
            config.num_modules * config.oscillators_per_module,
        }:
            raise ValueError("rho_values must have length oscillators_per_module or total oscillators")
        if config.omega_values is not None and len(config.omega_values) not in {
            config.oscillators_per_module,
            config.num_modules * config.oscillators_per_module,
        }:
            raise ValueError("omega_values must have length oscillators_per_module or total oscillators")
        rhos = list(config.rho_values) if config.rho_values is not None else [config.rho_min, config.rho_max]
        if any(r <= 0.0 or r >= 1.0 for r in rhos):
            raise ValueError("rho values must be in (0, 1)")

    def _rand(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, generator=self._generator, dtype=self.dtype).to(self.device)

    def _randn(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=self._generator, dtype=self.dtype).to(self.device)

    def _init_grid_values(
        self, explicit: Sequence[float] | None, low: float, high: float, rho: bool
    ) -> torch.Tensor:
        m, o = self.config.num_modules, self.config.oscillators_per_module
        if explicit is not None:
            arr = np.asarray(explicit, dtype=np.float64)
            if arr.size == o:
                arr = np.tile(arr[None, :], (m, 1))
            else:
                arr = arr.reshape(m, o)
        elif rho:
            base = 1.0 - np.geomspace(1.0 - low, 1.0 - high, o)
            arr = np.tile(base[None, :], (m, 1))
        else:
            base = np.geomspace(low, high, o)
            module_jitter = np.linspace(0.92, 1.08, m)[:, None]
            arr = module_jitter * base[None, :]
        return torch.tensor(arr, dtype=self.dtype, device=self.device)

    def _init_rho(self) -> torch.Tensor:
        return self._init_grid_values(self.config.rho_values, self.config.rho_min, self.config.rho_max, rho=True)

    def _init_omega(self) -> torch.Tensor:
        return self._init_grid_values(self.config.omega_values, self.config.omega_min, self.config.omega_max, rho=False)

    @staticmethod
    def _rotation(omega: torch.Tensor) -> torch.Tensor:
        cos_w = torch.cos(omega)
        sin_w = torch.sin(omega)
        return torch.stack(
            [torch.stack([cos_w, -sin_w], dim=-1), torch.stack([sin_w, cos_w], dim=-1)],
            dim=-2,
        )

    def _init_input_coupling(self) -> torch.Tensor:
        scale = self.config.input_scale * torch.sqrt(1.0 - self.rho).unsqueeze(-1).unsqueeze(-1)
        return scale * self._randn(
            (self.config.num_modules, self.config.oscillators_per_module, 2, self.config.input_dim)
        )

    def _init_adjacency(self) -> torch.Tensor:
        m = self.config.num_modules
        adjacency = torch.zeros(m, m, dtype=self.dtype, device=self.device)
        topology = self.config.coupling_topology
        if topology in {"adjacent", "adjacent_plus_random"}:
            for idx in range(m):
                if idx > 0:
                    adjacency[idx, idx - 1] = 1.0
                if idx < m - 1:
                    adjacency[idx, idx + 1] = 1.0
        if topology == "ring":
            for idx in range(m):
                adjacency[idx, (idx - 1) % m] = 1.0
                if self.config.ring_bidirectional:
                    adjacency[idx, (idx + 1) % m] = 1.0
        if topology in {"random_sparse", "adjacent_plus_random"}:
            random_edges = (self._rand((m, m)) < self.config.coupling_density).to(self.dtype)
            random_edges.fill_diagonal_(0.0)
            adjacency = torch.clamp(adjacency + random_edges, 0.0, 1.0)
        return adjacency

    def _init_coupling_weights(self) -> torch.Tensor:
        m, d = self.config.num_modules, self.module_state_dim
        weights = self._randn((m, m, d, d)) / math.sqrt(d)
        return weights * self.adjacency.view(m, m, 1, 1)

    def _init_hub_weights(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.config.coupling_topology != "hub":
            return None, None
        d = self.module_state_dim
        hub_in = self._randn((self.config.hub_dim, d)) / math.sqrt(d)
        hub_out = self._randn((self.config.num_modules * d, self.config.hub_dim)) / math.sqrt(self.config.hub_dim)
        return hub_in, hub_out

    def reset_state(self, batch_size: int = 1) -> torch.Tensor:
        return torch.zeros(
            batch_size,
            self.config.num_modules,
            self.config.oscillators_per_module,
            2,
            dtype=self.dtype,
            device=self.device,
        )

    def reset_hub(self, batch_size: int = 1) -> torch.Tensor | None:
        if self.config.coupling_topology != "hub":
            return None
        return torch.zeros(batch_size, self.config.hub_dim, dtype=self.dtype, device=self.device)

    def _activated_flat_state(self, state: torch.Tensor) -> torch.Tensor:
        flat = state.reshape(state.shape[0], self.config.num_modules, self.module_state_dim)
        if self.config.coupling_activation == "raw":
            return flat
        if self.config.coupling_activation == "tanh":
            return torch.tanh(flat)
        raise ValueError("coupling_activation must be 'raw' or 'tanh'")

    def _coupling_drive(self, state: torch.Tensor) -> torch.Tensor:
        if self.config.coupling_strength == 0.0 or self.config.coupling_topology in {"none", "hub"}:
            return torch.zeros_like(state)
        source = self._activated_flat_state(state)
        drive = torch.einsum("bni,mnoi->bmo", source, self.coupling_weights)
        return drive.reshape_as(state)

    def _hub_drive(self, state: torch.Tensor, hub: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.config.coupling_topology != "hub":
            return torch.zeros_like(state), hub
        assert hub is not None and self.hub_in is not None and self.hub_out is not None
        summary = self._activated_flat_state(state).mean(dim=1)
        hub = self.config.hub_decay * hub + self.config.coupling_strength * (summary @ self.hub_in.T)
        feedback = hub @ self.hub_out.T
        return feedback.reshape_as(state), hub

    def _step(self, state: torch.Tensor, u_t: torch.Tensor, hub: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        rotated = torch.einsum("moij,bmoj->bmoi", self.rotation, state)
        drive = torch.einsum("bq,moiq->bmoi", u_t, self.input_coupling)
        coupled = self._coupling_drive(state)
        hub_feedback, hub = self._hub_drive(state, hub)
        state = self.rho.unsqueeze(-1) * rotated + drive + self.config.coupling_strength * coupled + hub_feedback
        if self.config.noise_std > 0.0:
            state = state + self.config.noise_std * torch.randn_like(state)
        if self.config.state_clip is not None:
            state = torch.clamp(state, -self.config.state_clip, self.config.state_clip)
        return state, hub

    def _features(self, state: torch.Tensor, hub: torch.Tensor | None = None) -> torch.Tensor:
        b = state.shape[0]
        flat = state.reshape(b, self.config.num_modules, self.module_state_dim)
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
            projected = torch.einsum("bmi,mfi->bmf", flat, self.feature_k) + self.feature_phase.unsqueeze(0)
            parts.extend([torch.cos(projected), torch.sin(projected)])
        features = torch.cat([part.reshape(b, -1) for part in parts], dim=-1)
        if hub is not None:
            features = torch.cat([features, hub], dim=-1)
        return features

    @torch.no_grad()
    def forward(
        self,
        inputs: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        return_last: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor | None]]:
        x = torch.as_tensor(inputs, dtype=self.dtype, device=self.device)
        x, unbatched = ensure_batched_sequence(x)
        state = self.reset_state(x.shape[0]) if initial_state is None else initial_state.to(self.device, self.dtype)
        hub = self.reset_hub(x.shape[0])
        outputs = []
        for t in range(x.shape[1]):
            state, hub = self._step(state, x[:, t, :], hub)
            outputs.append(self._features(state, hub))
        features = torch.stack(outputs, dim=1)
        if unbatched:
            features = features.squeeze(0)
            state = state.squeeze(0)
            hub = None if hub is None else hub.squeeze(0)
        if return_last:
            return features, (state, hub)
        return features

    __call__ = forward
