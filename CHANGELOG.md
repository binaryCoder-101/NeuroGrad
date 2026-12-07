# Changelog

All notable changes to NeuroGrad. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [semantic versioning](https://semver.org/).

## [1.0.0] - 2026-12-07

First release meant to be shown to other people: every feature is tested, benchmarked and documented.

### Added

- **Benchmarks** of the scalar engine, the tensor engine and PyTorch on one CPU: per-operation overhead, a full training step from 47 to about a million parameters at batch sizes 1, 32 and 256, a forward / backward / optimizer split, and the cost of Python's garbage collector for the scalar engine. `python bench/run.py` measures everything and redraws the charts. Results and environment are saved in `bench/results/`, and `docs/bench/README.md` explains every number and the fairness rules.
- **README GIFs** of stepping through backpropagation, training on the spiral, and the "Exploding gradients" preset being fixed.
- This changelog, and an MIT `LICENSE`, also declared in the package metadata.

### Changed

- The README is reorganized to open with the pitch, a demo and a quickstart, then features, architecture, benchmarks and testing.

### Fixed

- **Training mode:** between 1024 and 1279 px wide (a half-width browser window, or a tablet in landscape) the decision boundary shrank to a thumbnail of under 150 px, because the stacked layout was still locked to the window height. The page now scrolls instead, and the boundary keeps its full size. Layouts at 1280 px and wider are unchanged.

## [0.4.0] - 2026-12-07

### Added

- **Gradient health panel** in Training mode: the gradient norm of every layer on a log scale, with the share of dead ReLU and saturated tanh units, and warnings for vanishing gradients, exploding gradients, dead ReLUs and NaN. Each warning explains the problem, offers a one-click fix, and says how language models deal with the same thing.
- **"Break it" presets** that reliably cause exploding gradients, vanishing gradients and dead ReLUs. A test checks that each preset triggers its warning and that its fix clears it.
- **Optimizer race:** SGD, Momentum and Adam train three copies of the same network side by side, with a shared loss chart and a scoreboard.

## [0.3.0] - 2026-12-07

### Added

- **Tensor engine** (`neurograd.tensor`): a NumPy-backed `Tensor` with broadcasting, `@`, reductions over axes, indexing, and `softmax`, `log_softmax`, `cross_entropy` and `binary_cross_entropy_with_logits`. Every operation is checked against PyTorch in `float64` to within `1e-9` and against finite differences.
- **Tensor networks** (`neurograd.tensor.nn`): `Linear`, `Tanh`, `ReLU`, `Sigmoid`, `Sequential` and `MLP`, with default, Xavier and He initialization, plus two deliberately broken ones.
- **Diagnostics** (`neurograd.diagnostics`) and a config-driven training API (`neurograd.training`).
- **Training mode** in the playground: train a network on 2D datasets and watch the decision boundary, loss and accuracy update live. Everything is a setting. NumPy loads only the first time Training mode opens.

## [0.2.0] - 2026-12-06

### Added

- **The playground** (Svelte and Pyodide): **Expression mode** draws the computation graph of a formula and steps through backpropagation one node at a time, showing the chain-rule arithmetic. Six worked examples, draggable inputs, light and dark themes and shareable links.
- A formula parser that checks the syntax tree against an allow-list and never calls `eval`.
- A backward-pass tracer that records each step as data, so the UI can step backward as well as forward.

## [0.1.0] - 2026-12-06

### Added

- **Scalar engine** (`Value`) with an iterative topological sort, so very deep graphs don't hit the recursion limit. Operations: `+ - * / **`, `tanh`, `exp`, `log`, `relu`, `sigmoid`.
- `Neuron`, `Layer` and `MLP`; `mse`, `hinge`, binary cross-entropy and L2 regularization.
- Optimizers: SGD with momentum and weight decay, Adam and AdamW, and `clip_grad_norm`, written once for both engines.
- Seeded datasets: moons, circles, spiral and XOR.
- Tests comparing values and gradients with PyTorch.

[1.0.0]: https://github.com/binaryCoder-101/NeuroGrad/compare/v0.4.0...v1.0.0
[0.4.0]: https://github.com/binaryCoder-101/NeuroGrad/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/binaryCoder-101/NeuroGrad/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/binaryCoder-101/NeuroGrad/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/binaryCoder-101/NeuroGrad/releases/tag/v0.1.0
