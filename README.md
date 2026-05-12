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
