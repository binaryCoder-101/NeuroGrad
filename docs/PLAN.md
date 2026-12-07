# NeuroGrad — Implementation Plan

## Product

**NeuroGrad Playground**: an interactive web app where you can watch a neural network learn, powered by NeuroGrad, a from-scratch autograd library with two engines that runs in the browser via Pyodide.

- **Expression mode**: type a formula, see its computation graph, and step through backpropagation one node at a time.
- **Training mode**: train a small MLP on 2D datasets and watch the decision boundary and loss update live.
- **Gradient health**: per-layer gradient diagnostics that detect vanishing gradients, exploding gradients and dead ReLUs, with one-click fixes.
- **Optimizer race**: SGD vs. Momentum vs. Adam on the same network, side by side.
- **Benchmarks**: scalar engine vs. tensor engine vs. PyTorch, with the size at which PyTorch takes over marked.

### Two engines, two jobs

| Engine | Built on | Used for | Why |
|---|---|---|---|
| `neurograd.scalar` (`Value`) | pure Python | Expression mode, notebooks | One node per number is what makes the graph worth looking at |
| `neurograd.tensor` (`Tensor`) | NumPy | Training mode, health panel, optimizer race | Fast enough to train live in the browser |

### Non-goals (to prevent scope creep)

- No GPU, no transformers.
- No backend server, accounts, or database. The whole app is static files.
- No "faster than PyTorch" claims. The benchmark reports where each engine wins, measured fairly.

### Principles

- **NumPy is the only runtime dependency.** `neurograd.scalar` imports nothing outside the standard library. PyTorch is a *test and benchmark* dependency only.
- **The JS side does no math.** Python computes everything and returns JSON; JS only draws it.
- **Every operation is verified against PyTorch** before anything is built on it.
- **Ship early.** Deploy as soon as Expression mode works, then improve the live site.

---

## Target repo layout

```
NeuroGrad/
├── src/neurograd/
│   ├── __init__.py
│   ├── scalar/
│   │   ├── engine.py      # Value + autograd
│   │   ├── nn.py          # Module, Neuron, Layer, MLP
│   │   └── losses.py      # mse, hinge, binary cross-entropy
│   ├── tensor/
│   │   ├── tensor.py      # Tensor + autograd (NumPy-backed)
│   │   ├── functional.py  # softmax, log_softmax, cross_entropy, ...
│   │   └── nn.py          # Module, Linear, MLP, activations, init schemes
│   ├── optim.py           # SGD, Momentum, Adam, clip_grad_norm (work with both engines)
│   ├── data.py            # moons, circles, spiral, xor (seeded)
│   ├── expr.py            # safe expression parser → Value graph
│   ├── viz.py             # graph_to_dict, backward_trace, draw_dot (optional)
│   ├── diagnostics.py     # gradient / activation health stats (tensor models)
│   └── web_api.py         # JSON-in/JSON-out functions the web app calls
├── tests/
│   ├── conftest.py        # torch comparison + finite-difference helpers
│   ├── scalar/            # test_engine.py, test_nn.py, test_losses.py
│   ├── tensor/            # test_tensor.py, test_broadcasting.py, test_functional.py, test_nn.py
│   ├── test_optim.py
│   ├── test_expr.py
│   ├── test_viz.py
│   ├── test_diagnostics.py
│   └── test_web_api.py
├── bench/
│   ├── run.py             # benchmark runner → results/*.csv
│   ├── plot.py            # CSV → charts in docs/bench/
│   └── results/
├── examples/
│   ├── 01_prototype.ipynb     # the current notebook, moved here
│   ├── 02_scalar_moons.ipynb
│   └── 03_tensor_spiral.ipynb
├── web/                       # Vite + Svelte + TypeScript + Tailwind
│   ├── index.html
│   ├── public/                # built neurograd wheel is copied here
│   └── src/
│       ├── App.svelte
│       ├── lib/worker.ts      # Pyodide runs here (background thread)
│       ├── lib/bridge.ts      # promise-based RPC to the worker
│       ├── components/        # GraphView, BoundaryCanvas, LossChart, HealthPanel, ...
│       └── modes/             # ExpressionMode, TrainingMode, OptimizerRace
├── scripts/build_wheel.sh     # build wheel → copy into web/public
├── docs/
│   ├── PLAN.md
│   └── bench/                 # benchmark charts + write-up
├── .github/workflows/
│   ├── ci.yml                 # lint + tests on every push
│   └── deploy.yml             # build + deploy to GitHub Pages
├── pyproject.toml
├── .gitignore
└── README.md
```

---

## Release overview

| Release | Phases | What you can show |
|---|---|---|
| **v0.1** | 0–3 | Scalar engine library, tested against PyTorch |
| **v0.2** | 4–6 | **Live site:** Expression mode |
| **v0.3** | 7–9 | Tensor engine + Training mode |
| **v0.4** | 10–11 | Gradient health panel + optimizer race |
| **v1.0** | 12–13 | Benchmarks, README, PyPI, write-ups |

---

## Phase 0: Project setup

- [ ] `.gitignore` (`.venv/`, `__pycache__/`, `dist/`, `node_modules/`, `.ipynb_checkpoints/`, `web/public/*.whl`)
- [ ] `pyproject.toml` with `src/` layout, Python ≥ 3.10, runtime dependency: `numpy`
  - dev extras: `pytest`, `torch` (CPU build), `ruff`, `build`, `jupyter`, `graphviz`, `matplotlib`
- [ ] Move `prototype.ipynb` → `examples/01_prototype.ipynb`
- [ ] `ci.yml`: install `.[dev]`, run `ruff check` and `pytest`

**Done when:** `pip install -e ".[dev]"` works, `pytest` runs, CI is green.

---

## Phase 1: Scalar engine (finish and harden `Value`)

Move `Value` from the notebook into `scalar/engine.py`, then:

- [ ] Missing operators: `__radd__`, `__rsub__`, `__rtruediv__` (so `1 + a`, `1 - a`, `1 / a` work)
- [ ] New ops: `relu()`, `log()`, `sigmoid()`
- [ ] `grad` initialized as `0.0` (float, not int)
- [ ] **Iterative** topological sort in `backward()` instead of recursion. Pyodide's WASM stack is smaller than native Python's, and long chains of operations create deep graphs.
- [ ] Keep an **ordered** tuple of children (`_children`) alongside `_prev`. A set loses operand order, and Expression mode needs it to explain `a.grad += b.data × out.grad` correctly.

**Tests** (`tests/scalar/test_engine.py`)
- [ ] Every op: value and gradient match PyTorch. Use `torch.tensor(x, dtype=torch.float64)`, not `torch.Tensor([...]).double()`, which rounds through float32 first (this caused the 0.70710669 mismatch in the notebook).
- [ ] Finite-difference gradient check helper (independent of PyTorch; reused for tensors later)
- [ ] Node reuse: `b = a + a`, `a * a`, and diamond-shaped graphs accumulate correctly
- [ ] Deep chain (e.g. 5,000 sequential adds) runs `backward()` without hitting the recursion limit

**Done when:** all ops match PyTorch to `1e-9`.

---

## Phase 2: Scalar neural nets and training (end of the micrograd lecture)

- [ ] `scalar/nn.py`
  - `Module`: `parameters()`, `zero_grad()`
  - `Neuron(nin, activation="tanh" | "relu" | "linear")`, `Layer(nin, nout, ...)`, `MLP(nin, [nouts], activation=...)`
  - All randomness via `random.Random(seed)` → reproducible runs
- [ ] `scalar/losses.py`: `mse`, `hinge` (+ L2 regularization, as in micrograd's demo), `binary_cross_entropy`
- [ ] `data.py`: `make_moons`, `make_circles`, `make_spiral(n_classes=2|3)`, `make_xor`, each `(n, noise, seed) -> (X, y)` as plain lists (the tensor engine converts them with `np.asarray`)
- [ ] `examples/02_scalar_moons.ipynb`: train 2-16-16-1 and plot the decision boundary

The scalar MLP is for learning and notebooks. The browser's Training mode uses the tensor engine (Phase 7), so the scalar engine doesn't need to be fast.

**Tests**
- [ ] Parameter counts (e.g. `MLP(2, [16, 16, 1])` → 337)
- [ ] Overfit 4 points to near-zero loss
- [ ] BCE gradient matches PyTorch's `binary_cross_entropy`

**Done when:** moons reaches ≥ 95% accuracy in the notebook.

---

## Phase 3: Optimizers (one step past micrograd)

- [ ] `optim.py`, written **once for both engines**: each parameter exposes `.data` and `.grad`, which are floats for `Value` and NumPy arrays for `Tensor`. The update math (`m = b1*m + (1-b1)*g`, ...) is the same for both, so keep optimizer state in the same type as `p.data` (e.g. initialize with `p.data * 0`).
  - `Optimizer` base: `zero_grad()`, `step()`
  - `SGD(params, lr, momentum=0.0)`
  - `Adam(params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)` (decoupled weight decay = AdamW)
  - `clip_grad_norm(params, max_norm) -> float` (returns the pre-clip norm, which the health panel displays)

**Tests**
- [ ] 10 steps of each optimizer on `Value` parameters match `torch.optim` to `1e-9` from identical starting parameters (tensor versions get the same tests in Phase 7)
- [ ] `clip_grad_norm` matches `torch.nn.utils.clip_grad_norm_`

**Done when:** optimizer tests pass. **Release `v0.1.0`** (library only).

---

## Phase 4: Python side of Expression mode

- [ ] `expr.py`: `parse_expression(src: str, values: dict[str, float]) -> Value`
  - Uses `ast.parse(src, mode="eval")` and walks an **allow-list** of node types: numbers, variable names, `+ - * / **`, unary `-`, and calls to `tanh/exp/relu/log/sigmoid`. Anything else raises a friendly error. **Never `eval()`.**
  - Auto-labels intermediate nodes with their source text (`ast.unparse`), so the graph shows `x1*w1`, not `?`.
  - Returns the list of free variables so the UI can render an input field for each.
- [ ] `viz.py`
  - `graph_to_dict(root) -> {"nodes": [...], "edges": [...]}` with stable per-graph IDs (`n0, n1, ...`) and `label/data/grad/op` on each node
  - `backward_trace(root) -> list[frame]`: runs backprop one node at a time and records, per step: the node being processed, the grads that changed, and a human-readable rule, e.g.
    `"x1*w1 = x1 × w1  →  x1.grad += w1.data × out.grad = -3.0 × 0.5 = -1.5"`
  - Keep `draw_dot` (graphviz) for notebook use, imported lazily so graphviz stays optional
- [ ] `web_api.py` (expression part). This is the **only** module the web app talks to; it holds session state, and every function takes and returns JSON-serializable data:
  - `expression_build(src, values)` → graph + free variables
  - `expression_backward_trace()` → frames

**Tests:** the parser rejects `__import__('os')`, attribute access, lambdas, etc.; trace frames give the same grads as `backward()`; `web_api` outputs round-trip through `json.dumps`.

**Done when:** you can drive Expression mode from a Python REPL using only `web_api`.

---

## Phase 5: Web app skeleton

- [ ] `npm create vite@latest web -- --template svelte-ts`, add Tailwind
- [ ] `scripts/build_wheel.sh`: `python -m build --wheel` → copy `dist/*.whl` into `web/public/`
- [ ] `worker.ts`: load Pyodide (pinned version, from CDN), `micropip.install()` the wheel (this also pulls Pyodide's prebuilt NumPy), import `neurograd.web_api`, answer RPC messages
- [ ] `bridge.ts`: `call(fn, args) -> Promise<result>` using request IDs over `postMessage`; surface Python exceptions as readable UI errors
- [ ] Loading screen with progress (Pyodide + NumPy take a few seconds on first visit)
- [ ] App shell: header, mode tabs (Expression / Training / Race), footer with GitHub link
- [ ] `deploy.yml`: build wheel → copy → `vite build` (with `base: "/NeuroGrad/"`) → GitHub Pages

**Done when:** the deployed page loads Pyodide and shows the NeuroGrad version from Python.

---

## Phase 6: Expression mode → **first public release**

- [ ] Formula input + auto-generated value inputs for each variable
- [ ] Presets: *Single neuron*, *Node reuse (`a*a + a`)*, *tanh decomposed into exp*, *Sigmoid*
- [ ] `GraphView` (Cytoscape.js + dagre, left-to-right): record-style nodes showing `label | data | grad`, small op nodes in between
- [ ] Controls: **Forward**, **Step backward**, **Play**, **Reset**
- [ ] Current node highlighted; updated grads flash; explanation panel shows the chain-rule line from the frame
- [ ] Shareable URL: formula and values encoded in the query string

**Done when:** the "single neuron" preset reproduces the notebook's gradients (`x1 = -1.5, w1 = 1.0, x2 = 0.5, w2 = 0.0`). Then **deploy and tag `v0.2.0`**.

---

## Phase 7: Tensor engine

> **Prerequisite:** watch Karpathy's makemore series through Part 4, "Becoming a Backprop Ninja". It works through tensor-level backprop by hand, including the broadcasting cases that make this phase hard.

- [x] `tensor/tensor.py`: `Tensor(data, requires_grad=False)` wrapping a `float64` NumPy array
  - Ops: `+ - * /` (with broadcasting), `**` (scalar exponent), `@` (matmul), `sum(axis, keepdims)`, `mean(axis, keepdims)`, `max(axis)`, `reshape`, `.T`, indexing, `tanh`, `relu`, `exp`, `log`, `sigmoid`
  - `unbroadcast(grad, shape)` helper: sums the gradient back down to the input's original shape. Every broadcasting op's backward pass goes through this; it's where most bugs will be.
  - Iterative topological sort (same approach as Phase 1)
  - `no_grad()` context manager: forward passes build no graph (used for the decision-boundary grid)
- [x] `tensor/functional.py`: `softmax`, `log_softmax` (via log-sum-exp, numerically stable), `cross_entropy(logits, targets)`, `binary_cross_entropy_with_logits`, `mse`, `hinge`
- [x] Extend the Phase 3 optimizer tests to `Tensor` parameters

**Tests**
- [x] Every op: values and gradients match PyTorch on random inputs
- [x] Broadcasting cases for every binary op: `(3,1)+(1,4)`, `(5,)+(2,5)`, `(2,3)+scalar`, `(4,1,3)*(2,3)`
- [x] Finite-difference gradient checks (helper from Phase 1)
- [x] `cross_entropy` with logits around `1000` gives no `inf`/`nan` and matches `torch.nn.functional.cross_entropy`
- [x] A small `Value` expression and the same expression as a 1-element `Tensor` give identical gradients

**Done when:** every op and loss matches PyTorch to `1e-9`, broadcasting included.

---

## Phase 8: Tensor networks, diagnostics, and training API

- [ ] `tensor/nn.py`
  - `Module` (`parameters()`, `zero_grad()`), `Linear(nin, nout, init=...)`, `Tanh`, `ReLU`, `Sequential`, `MLP(nin, [nouts], activation=...)`
  - `init` options: `"default"`, `"xavier"`, `"he"`, plus deliberately bad `"too_small"` / `"too_large"` (used to demonstrate failures in Phase 10)
  - Randomness via `np.random.default_rng(seed)`
  - Activation layers keep their last output, so diagnostics can count dead ReLUs
- [ ] `examples/03_tensor_spiral.ipynb`: 3-class spiral trained with softmax cross-entropy. This is the same loss LLMs are pre-trained with, applied to 3 classes instead of a ~50k-token vocabulary.
- [ ] `diagnostics.py`: `layer_stats(model) -> list[dict]`
  - Per layer: gradient norm, mean |grad|, weight norm, update/weight ratio, fraction of dead ReLUs (units that output 0 for every input in the batch)
  - `warnings(stats) -> list[dict]` with `{kind, layer, message, suggested_fix}` for `vanishing`, `exploding`, `nan`, `dead_relu`
- [ ] `web_api.py` (training part):
  - `training_create(config)` → `{ok, n_params}`
  - `training_step(n_steps)` → `{step, loss, accuracy, grad_norm}`
  - `training_boundary(resolution)` → grid of class probabilities (one batched forward pass under `no_grad()`)
  - `training_health()` → stats + warnings
  - `race_create(config)`, `race_step(n_steps)` → per-optimizer metrics

**Tests:** parameter counts match the equivalent `torch.nn` model; 3-class spiral reaches ≥ 95%; diagnostics fire on deliberately broken setups (see Phase 10 presets); `web_api` outputs round-trip through `json.dumps`.

**Done when:** you can drive every training feature from a Python REPL using only `web_api`.

---

## Phase 9: Training mode

- [ ] Config sidebar: dataset (incl. 3-class spiral), noise, sample count, hidden layers (e.g. `16,16`), activation, init, loss, optimizer, learning rate, batch size, gradient clipping on/off, seed
- [ ] `BoundaryCanvas`: class-probability grid as a color field with data points on top
- [ ] `LossChart` (uPlot): loss and accuracy over steps
- [ ] Controls: **Train / Pause**, **Step**, **Reset**; steps/sec counter
- [ ] Training runs in batches of steps per worker call, so the UI never freezes

**Done when:** 3-class spiral trains to ≥ 95% in the browser with a smooth-looking boundary. **Tag `v0.3.0`.**

---

## Phase 10: Gradient health panel

- [ ] Per-layer bar chart of gradient norms (log scale) and dead-ReLU percentage
- [ ] Warning cards with a **"Try this"** button that applies the suggested fix (enable clipping, switch activation, lower LR, change init)
- [ ] "Break it" presets that reliably cause each failure:
  - *Exploding*: `too_large` init + high learning rate
  - *Vanishing*: 8-layer tanh network + `too_small` init
  - *Dead ReLUs*: ReLU + very high learning rate
- [ ] A short "Why this matters for LLMs" note per failure (gradient clipping in LLM training, careful init and normalization layers, why Adam is the default)

**Done when:** each preset triggers its warning, and its suggested fix makes the warning go away.

---

## Phase 11: Optimizer race

- [ ] Same seed, data and init for SGD, Momentum and Adam, trained in lockstep
- [ ] Three small boundary canvases + one shared loss chart

**Done when:** Adam visibly converges faster on spiral. **Tag `v0.4.0`.**

---

## Phase 12: Benchmarks (scalar vs. tensor vs. PyTorch)

Runs locally, not in the browser (PyTorch doesn't run in Pyodide). The results go into the README, the docs, and a static chart in the app.

- [ ] `bench/run.py`
  - **Per-op overhead:** time a tiny `add` and `matmul` in each engine. This isolates the fixed cost per operation from the math itself.
  - **Training step:** forward + backward + optimizer step for an MLP across hidden widths `[4, 16, 64, 256, 1024]` and batch sizes `[1, 32, 256]`
  - Engines: `scalar` (small sizes only; it will be orders of magnitude slower), `tensor`, PyTorch eager
  - Output: `bench/results/*.csv` with hardware, OS, and library versions recorded
- [ ] **Fairness rules**, stated in the write-up:
  - Same dtype (`float64`) in every engine
  - Same thread count: `torch.set_num_threads(1)` and `OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` for NumPy, plus a second run with default threads
  - Warm-up runs, then the median of ≥ 30 timed runs
- [ ] `bench/plot.py`: time per step vs. model size, one line per engine, with the crossover point marked where PyTorch overtakes the tensor engine
- [ ] Write-up in `docs/bench/`: *where the time goes in a tiny network*. Covers why per-op overhead dominates small models, where PyTorch's kernels take over, and why the same overhead problem matters when an LLM generates text one token at a time (the reason tools like CUDA graphs and `torch.compile` exist).

**Done when:** the chart is reproducible with one command, and the write-up explains every number in it.

---

## Phase 13: Ship and present

- [ ] README rewrite, in this order: one-line pitch → GIF of step-backward → **live demo link** → `pip install` + 10-line quickstart (one scalar, one tensor) → feature list → architecture diagram → benchmark chart → testing approach (every op and optimizer verified against PyTorch) → credits (built after Andrej Karpathy's micrograd)
- [ ] Record GIFs: Expression mode stepping, spiral training, the "exploding" preset being fixed
- [ ] Publish to PyPI (check name availability first; pick a fallback name if `neurograd` is taken)
- [ ] `CHANGELOG.md`, `v1.0.0` tag
- [ ] Write-up: *"What a 50-neuron network taught me about why LLM training needs gradient clipping"*

---

## Risks

| Risk | Mitigation |
|---|---|
| Broadcasting gradient bugs in the tensor engine | Single `unbroadcast` helper; PyTorch tests with explicit broadcast shapes; finite-difference checks |
| Recursion limit in WASM | Iterative topological sort in both engines |
| Slow first load (Pyodide + NumPy are several MB) | Loading screen; browser caches them on later visits |
| Graph unreadable for big expressions | Cap Expression mode at ~150 nodes with a clear message |
| Unfair or misleading benchmarks | Fairness rules in Phase 12, published with the results; report where PyTorch wins too |
| Scope creep | The non-goals list above; ship v0.2 before starting the tensor engine |

## Who writes what

Phases 1–3 and 7 are the learning core: the scalar engine, optimizers and tensor engine. Write them yourself, and use the PyTorch tests as your feedback loop. The other phases are product engineering, where scaffolding help (worker/bridge, Cytoscape, CI and deploy setup, benchmark plotting) saves time without costing you understanding.
