# Multi-Scale Grid Memory Network (MSGMN)

This repository is a research prototype for grid-cell-inspired reservoir/RNN
architectures. The current main model is **Multi-Scale Grid Memory Network
(MSGMN)** in `grid_reservoir.models.msgmn`.

MSGMN is deliberately **not** an ESN hybrid. It combines three grid-inspired
parts:

- damped oscillatory memory states, which provide fading temporal traces,
- persistent toroidal phase states, which support path-integration-like memory,
- cross-scale beat/Fourier features, which mix grid modules without random
  recurrent all-to-all coupling.

Only the readout is trained by default with ridge regression. Recurrent and
feature-generation parameters are fixed, so the default model avoids BPTT. This
is an experimental prototype, not a success claim; the benchmarks are meant to
show where the inductive bias helps and where it does not.

## MSGMN Dynamics

Each module has a damped oscillator branch:

```text
z_m[t+1] = rho_m R(omega_m) z_m[t] + B_m u[t]
```

with `rho_m < 1`, and a persistent phase branch:

```text
theta_m[t+1] = theta_m[t] + S_m E_m u[t] mod 2pi
```

The reservoir state concatenates raw oscillator features, oscillator Fourier
features, phase sin/cos features, phase Fourier features, and optional
cross-scale beat features. Feature groups are standardized with training-set
statistics only, and the validation split selects ridge alpha plus optional
group weights.

## Commands

```bash
uv sync
uv run pytest
uv run python experiments/run_benchmarks.py
uv run python experiments/run_msgmn_benchmarks.py
uv run python experiments/ablation_msgmn.py
uv run python experiments/plot_results.py
```

Main MSGMN outputs:

- `results/msgmn_results.json`
- `results/msgmn_results.csv`
- `results/msgmn_ablation.json`
- `results/msgmn_ablation.csv`
- `results/msgmn_summary.csv`
- `results/figures/msgmn_*.png`

## Interpreting MSGMN Results

Evidence for MSGMN would be improved performance over oscillatory-grid and ESN
references on path integration, quasi-periodic prediction, long-delay memory, or
chaotic prediction at comparable reservoir size. Evidence against it would be
phase-only behavior, poor memory probes, unstable states, or consistent losses
against simpler independent damped oscillators.

Recent small benchmark results are mixed but encouraging: persistent phase
features greatly improve periodic path integration, damped oscillators remain
important for memory, and cross-scale beat features help some nonlinear tasks
but can hurt if overweighted.

---

# Modular Grid Reservoir Network (MGRN)

This repository now contains a research prototype for **Modular Grid Reservoir
Network (MGRN)** in the `grid_reservoir` package. MGRN is an experimental
reservoir/RNN architecture built from multiple damped oscillatory grid-like
modules with optional sparse inter-module coupling.

The central hypothesis is modest and testable: weakly coupled grid-cell-like
modules may combine continuous memory, multi-scale phase coding, and sparse
nonlinear mixing in ways that help tasks involving periodic dynamics, path
integration, continuous latent-state tracking, and long-horizon memory. The
code does not assume this is true; it runs benchmarks and ablations to test it.

## What MGRN Is

Each local module contains damped 2D oscillators:

```text
s[t+1] = rho R(omega) s[t] + B u[t]
```

with `rho < 1`, so the module has fading memory. The exposed reservoir features
include raw oscillator states, radii, optional phase sin/cos features, and
Fourier/grid-like nonlinear features. The main MGRN model then connects modules
through fixed sparse inter-module recurrent connections:

```text
s_m[t+1] = local_oscillator_update + epsilon * sum_n C_mn phi(s_n[t])
```

The recurrent weights are fixed by default. Only the readout is trained with
ridge regression, so the default experiments avoid BPTT.

## Why Modular Grid Modules?

Biological grid cells appear in modules with different scales and periodic
codes. MGRN borrows that inductive bias but keeps it computationally simple:
damped oscillators provide signed fading traces, while multi-scale frequencies
and nonlinear features provide periodic expansion. Sparse coupling is meant to
mix modules without turning the reservoir into an unstructured dense random RNN.

This differs from:

- **Vanilla ESN:** MGRN has structured oscillator modules and explicit
  inter-module topology instead of one generic sparse random recurrent matrix.
- **Standard trained RNN/GRU/LSTM:** the default MGRN does not train recurrent
  dynamics with BPTT; it trains only a linear readout.

## Commands

```bash
uv sync
uv run pytest
uv run python experiments/run_benchmarks.py
uv run python experiments/ablation_coupling.py
uv run python experiments/plot_results.py
```

Additional diagnostics:

```bash
uv run python experiments/memory_probe.py
uv run python experiments/ablation_modules.py
```

Main outputs:

- `results/results.json`
- `results/results.csv`
- `results/ablation_coupling.json`
- `results/ablation_coupling.csv`
- `results/memory_probe.json`
- `results/memory_probe.csv`
- `results/figures/`

## Interpreting Results

Evidence for the hypothesis would look like:

- `epsilon=0` independent modules work but are under-mixed,
- small nonzero `epsilon` improves some tasks,
- large `epsilon` hurts performance or destabilizes/collapses states,
- MGRN or ESN+MGRN beats ESN on grid-relevant tasks without losing badly on
  NARMA or chaotic prediction.

Evidence against the hypothesis would be: coupling consistently worsens
performance, memory capacity collapses, states explode/vanish, or a tuned ESN
dominates at similar reservoir size and readout complexity.

The current code is a prototype, not a success claim. Early runs should be read
as diagnostics for which inductive biases are useful.

---

## Previous GCRN Prototype Notes

# Grid RNN: GridCell Reservoir Network prototype

This repository is a research prototype for a grid-cell-inspired recurrent
reservoir called **GridCell Reservoir Network (GCRN)**. The question is whether
toroidal phase dynamics and grid/Fourier feature expansions can provide useful
long-horizon temporal memory without training recurrent weights through
backpropagation through time.

The code compares:

- a vanilla Echo State Network (ESN) baseline,
- a fixed GridCell Reservoir Network (GCRN),
- a damped OscillatoryGridReservoir branch,
- a hybrid reservoir that concatenates ESN and GCRN features.

Only the readout is trained in the main experiments, using closed-form ridge
regression. An optional PyTorch readout optimizer and a clearly separate
trainable GCRN variant are included for comparison work.

## Why grid cells?

Biological grid cells encode position with multi-scale periodic structure. GCRN
borrows that idea by representing reservoir state as multiple toroidal phase
modules. Inputs move the phases; fixed Fourier and grid-like nonlinear features
expand those phases into a high-dimensional state for a linear readout.

A pure torus flow would not forget. The implemented GCRN uses leaky angular
updates plus weak damping toward module-specific home phases, giving a fading
memory mechanism while retaining long-lived quasi-periodic structure.

## Install

```bash
uv sync
```

## Test

```bash
uv run pytest
```

## Run benchmarks

```bash
uv run python experiments/run_benchmarks.py
uv run python experiments/plot_results.py
```

Results are written to:

- `results/results.json`
- `results/results.csv`
- `results/figures/`

The redesigned v2 benchmark adds separately standardized hybrid blocks,
validation-selected ridge alpha, gamma sweeps for grid-feature scaling, an
oscillatory grid branch, memory-probe diagnostics, and circular path-integration
error:

```bash
uv run python experiments/run_benchmarks_v2.py
uv run python experiments/plot_results_v2.py
```

V2 outputs are written to:

- `results/results_v2.json`
- `results/results_v2.csv`
- `results/selection_v2.csv`
- `results/memory_probe_v2.csv`
- `results/path_trajectories_v2.json`
- `results/figures_v2/`

Run the GCRN ablations with:

```bash
uv run python experiments/ablation_gcrn.py
```

## Benchmarks

The default benchmark script runs small CPU-friendly versions of:

- NARMA-10 and NARMA-30,
- delayed memory with delays 10, 50, 100, and 200,
- one-step and 10-step quasi-periodic prediction,
- 2D periodic path integration from velocity with circular targets,
- Mackey-Glass chaotic one-step prediction.

Metrics include MSE, normalized RMSE, train time, reservoir dimension, trained
readout parameter count, state magnitude summaries, and delayed-memory
correlation capacity where applicable.

## Interpreting results

This code does not claim that GCRN works better by construction. Evidence in
favor of the architecture would look like repeated improvements over ESN at
similar reservoir sizes and seeds, especially on delayed memory, periodic
prediction, and path integration, without severe losses on NARMA or chaotic
prediction. Useful follow-up experiments should sweep reservoir size, noise,
module scales, phase dimension, leak, damping, and input coupling strength.

Negative or mixed results are still useful: they indicate which parts of the
toroidal inductive bias help, hurt, or need a different formulation.
