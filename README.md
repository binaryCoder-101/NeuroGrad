# NeuroGrad

**Watch backpropagation happen, one node at a time.**
A from-scratch autograd engine and neural network library, with an interactive playground that runs the real engine in your browser.

<p align="center">
  <img src="docs/gifs/expression-backward.gif" alt="Stepping through the backward pass of a single neuron: each step highlights one node and shows the chain-rule arithmetic that fills in its gradient" width="900">
</p>

### ▶ [Live demo: neurograd.netlify.app](https://neurograd.netlify.app/)

No install, no server. The Python engine is compiled to WebAssembly ([Pyodide](https://pyodide.org)) and runs locally in your browser. It's the same package you can install, not a JavaScript copy of it.

## Quickstart

```bash
pip install git+https://github.com/binaryCoder-101/NeuroGrad.git
```

> NeuroGrad isn't published on PyPI. A different package called `neurograd` exists there, so `pip install neurograd` will not install this project.

One scalar. Operations on `Value` objects build a computation graph, and `backward()` walks it in reverse applying the chain rule:

```python
from neurograd import Value

a, b = Value(2.0), Value(3.0)
c = a * b + a      # a is used twice, so its gradient accumulates
c.backward()

print(a.grad)      # 4.0  (b + 1)
print(b.grad)      # 2.0  (a)
```

One tensor. The same idea over whole NumPy arrays. Here is the loss every language model trains on, for one prediction over three candidate tokens:

```python
from neurograd.tensor import Tensor
from neurograd.tensor import functional as F

logits = Tensor([[2.0, 1.0, 0.1]], requires_grad=True)   # scores for 3 candidate tokens
loss = F.cross_entropy(logits, [0])                        # token 0 is correct
loss.backward()

print(round(loss.item(), 4))   # 0.417
print(logits.grad.round(3))    # [[-0.341  0.242  0.099]]  = probability - target
```

Training whole networks, with both engines, is in [More examples](#more-examples) below.

## What's inside

### The playground

**Expression mode.** Type a formula, and NeuroGrad draws its computation graph. Then step through the backward pass and watch the chain rule fill in every gradient.

- **Step, back, play** through backpropagation, one node at a time (keyboard: `←` `→` `Space`).
- **See the arithmetic.** Every step shows the exact update, for example `x1.grad += w1 × (x1 * w1).grad = −3.0 × 0.5 = −1.5`, and flags when a gradient *accumulates* because a value is used more than once.
- **Drag an input** and the gradients update live.
- **Six worked examples**, grouped as *Basics*, *Inside an LLM* and *Training problems*:
  - **Next-token loss:** softmax + cross-entropy, the loss language models train on. The gradient comes out as exactly *probability − target*.
  - **Attention:** one query attending to two tokens, in scalars.
  - **Vanishing gradients** vs. **Residual connection:** the same saturated network with and without a shortcut, showing why transformers use residual connections.
  - **Dead ReLU**, plus the single neuron from micrograd.
- Light and dark themes, and shareable links that reproduce exactly what you're looking at.

**Training mode.** Train a small neural network with the tensor engine and watch it learn, live.

<p align="center">
  <img src="docs/gifs/training-spiral.gif" alt="Training on the 3-class spiral: the decision boundary forms over the first hundred steps while the loss falls and accuracy climbs past 95%" width="900">
</p>

- **Decision boundary** redrawn as it trains: the network's predicted class for every point in the plane, shaded by confidence, with the data on top.
- **Loss and accuracy curves**, plus the gradient norm and steps per second.
- **Everything is a setting:** dataset (3-class spiral, 2-class spiral, moons, circles, XOR), noise, hidden layers, tanh / ReLU / sigmoid, initialization (including deliberately broken ones), cross-entropy / binary cross-entropy / hinge loss, SGD / momentum / Adam, learning rate, batch size, gradient clipping and seed.
- The default setup is the 3-class spiral with softmax cross-entropy, the same loss language models are pre-trained with, here over 3 classes instead of a 50,000-token vocabulary. It reaches over 95% accuracy in a few seconds.

**Gradient health panel.** The gradient norm of every layer on a log scale, with the share of dead ReLU or saturated tanh units. When something is wrong, a card explains it, offers a one-click **Try this** fix, and notes how language models deal with the same problem (gradient clipping, residual connections and LayerNorm, GELU and SwiGLU).

<p align="center">
  <img src="docs/gifs/fix-exploding.gif" alt="The Exploding gradients preset: a loss of 847 and a warning card; after Train, one giant step kills every ReLU and accuracy is stuck at 33%; applying the suggested fix clears the warnings and training reaches 95%" width="900">
</p>

- **Break it presets** that reliably cause exploding gradients, vanishing gradients and dead ReLUs. Each preset's suggested fix makes its warning go away, and a test checks this for every preset.
- The recording above shows why a preset loads paused: pressing Train lets one giant step kill the network, which is exactly what the card warns about.

**Optimizer race.** SGD, Momentum and Adam train three copies of the same network, with the same starting weights and the same data, side by side. Each gets its own live decision boundary, all three share a loss chart (log scale), and a scoreboard shows who reaches 95% accuracy first. At the learning rates Training mode suggests, Adam gets there in about 140 steps, Momentum in about 200 and SGD in about 600.

### The library

| Module | Contents |
|---|---|
| `neurograd.Value` | Scalar autograd node: `+ - * / **`, `tanh`, `exp`, `log`, `relu`, `sigmoid`. Backward pass is iterative, so very deep graphs don't hit the recursion limit. |
| `neurograd.MLP` | `Neuron`, `Layer`, and a seeded multi-layer perceptron (`tanh`, `relu` or `sigmoid` hidden layers). |
| `neurograd.scalar.losses` | `mse`, `hinge`, `binary_cross_entropy`, L2 regularization. |
| `neurograd.optim` | `SGD` (momentum, weight decay), `Adam` / AdamW, `clip_grad_norm`. One implementation works for both engines. |
| `neurograd.tensor` | NumPy-backed `Tensor` with broadcasting: `+ - * / **`, `@`, `sum`/`mean`/`max` over axes, `reshape`, `.T`, indexing, `tanh`, `exp`, `log`, `relu`, `sigmoid`, `softplus`, and a `no_grad()` context. |
| `neurograd.tensor.functional` | `softmax`, `log_softmax` (log-sum-exp), `cross_entropy`, `binary_cross_entropy_with_logits`, `mse`, `hinge`. Stable for logits in the thousands. |
| `neurograd.tensor.nn` | `Linear`, `Tanh`, `ReLU`, `Sigmoid`, `Sequential` and a seeded `MLP`, with `default` (PyTorch), `xavier` and `he` initialization, plus `too_small` / `too_large` for demonstrating failures. |
| `neurograd.diagnostics` | Per-layer gradient norm, update/weight ratio, dead-ReLU and saturation fractions, and warnings for vanishing, exploding and NaN gradients and dead ReLUs. |
| `neurograd.training` | Config-driven training sessions, the optimizer race, the "break it" presets, and the one-click fix for each diagnostics warning. |
| `neurograd.data` | Seeded `make_moons`, `make_circles`, `make_spiral`, `make_xor`. |
| `neurograd.expr`, `neurograd.viz` | Formula parser and backward-pass tracer behind the playground. |

Two engines, two jobs: the scalar engine (`Value`, pure Python) makes one node per number, which is what makes its graph worth looking at. The tensor engine (`Tensor`, NumPy) is fast enough to train live in the browser.

## More examples

<details>
<summary><b>Train a network with the scalar engine</b> (two moons)</summary>

```python
from neurograd import MLP
from neurograd.data import make_moons, to_signed
from neurograd.optim import Adam
from neurograd.scalar.losses import hinge

X, y = make_moons(60, noise=0.1, seed=0)
labels = to_signed(y)                                  # {0, 1} -> {-1, +1}

model = MLP(2, [8, 8, 1], activation="tanh", seed=0)   # 2 inputs, two hidden layers, 1 output
opt = Adam(model.parameters(), lr=0.05)

for step in range(30):
    loss = hinge([model(x) for x in X], labels)
    opt.zero_grad()
    loss.backward()
    opt.step()

accuracy = sum((model(x).data > 0) == (t > 0) for x, t in zip(X, labels)) / len(X)
print(f"loss {loss.data:.3f}, accuracy {accuracy:.0%}")   # loss 0.142, accuracy 97%
```

</details>

<details>
<summary><b>Train a network with the tensor engine</b> (3-class spiral), and check its gradient health</summary>

```python
import numpy as np

from neurograd.data import make_spiral
from neurograd.diagnostics import layer_stats, warnings
from neurograd.optim import Adam
from neurograd.tensor import functional as F
from neurograd.tensor.nn import MLP

X, y = map(np.array, make_spiral(300, noise=0.05, n_classes=3, seed=0))
model = MLP(2, [16, 16, 3], activation="tanh", seed=0)    # one matrix multiply per layer
opt = Adam(model.parameters(), lr=0.02)

for step in range(600):
    loss = F.cross_entropy(model(X), y)
    opt.zero_grad()
    loss.backward()
    opt.step()

print(warnings(layer_stats(model), loss.item()))   # []: no vanishing, exploding or dead units
```

</details>

The notebooks in [`examples/`](examples/) go further: `03_tensor_spiral.ipynb` draws the decision boundary and trains a deep sigmoid network whose gradients vanish.

## How it works

```
┌──────────────────────────── Browser ─────────────────────────────┐
│                                                                  │
│   UI (Svelte)                    Web Worker                      │
│   ───────────────                ────────────────────────        │
│   graph view            ◄─ JSON ─►  Pyodide (Python in WASM)     │
│   decision boundary                   ├─ neurograd package       │
│   loss curves, controls               │  (the same wheel as pip) │
│                                       └─ NumPy (Training, Race)  │
└──────────────────────────────────────────────────────────────────┘
        Static files on Netlify. No backend, no database.
```

- **All the math is in Python.** `neurograd.web_api` is the only entry point the UI calls. It takes and returns JSON, and the UI only draws what it receives.
- **Formulas are parsed, never executed.** The parser walks Python's `ast` against an allow-list (numbers, names, `+ - * / **`, and five functions). Anything else is rejected with an error pointing at the line and column. `eval` is never used.
- **The backward pass is recorded as data.** `backward_trace` replays backpropagation node by node and records, per step, the local derivative, its formula and each gradient before and after. That is what lets the UI step backward as well as forward.
- **Built as a wheel.** The build packages `neurograd` into a wheel that the page installs into Pyodide at startup.
- **NumPy loads only when it's needed.** The scalar engine uses only the standard library, so Expression mode starts without NumPy. Training mode and the optimizer race load it the first time one of them opens. A test checks that `import neurograd.web_api` never imports NumPy.
- **Training never blocks the page.** The UI asks the worker for a batch of steps at a time, sized so each call takes about 30 ms, and redraws the boundary between batches.

Stack: Python (the scalar engine uses only the standard library; the tensor engine uses NumPy), Svelte 5, Vite, Tailwind CSS, Cytoscape.js. The decision boundary and the training curves are drawn directly on canvas.

## Benchmarks

How fast are the two engines next to PyTorch, and why? [`bench/run.py`](bench/run.py) times a training step from 47 to a million parameters, splits it into phases, and redraws this chart with one command:

![Time per training step against model size](docs/bench/training_step.png)

- **Small networks are all overhead.** Up to a few thousand parameters and batch 32, a step costs about 140–240 µs in both the tensor engine and PyTorch, and the tensor engine is slightly faster at the smallest size (139 µs vs. 158 µs). The arithmetic takes under a microsecond; the rest is the fixed cost of each operation.
- **PyTorch wins once arrays are big, through memory handling rather than faster math.** It's 3.3× faster at a million parameters and batch 1, mostly because it updates weights in place and doesn't allocate gradients ahead of time. Its matrix multiply is no faster than NumPy's on one thread.
- **The scalar engine** is within 1.5× of the tensor engine on the smallest network and more than 2,000× slower on large ones. Over 80% of its time on big graphs went to Python's garbage collector.

The write-up, [*Where the time goes in a tiny network*](docs/bench/README.md), explains every number, the fairness rules (same weights, `float64`, thread counts, medians of 30 runs) and what this has to do with how LLMs generate text.

## Testing

Every operation, loss and optimizer in both engines is checked against PyTorch in `float64` to within `1e-9`, and the operations are also checked against finite differences:

- value and gradient for every `Value` operation, plus node reuse, diamond-shaped graphs and a 5,000-step chain;
- value and gradient for every `Tensor` operation, with each output element weighted differently so a misrouted gradient can't hide; every binary operation across a set of broadcasting shape pairs in both operand orders; `cross_entropy` with logits around 1000;
- SGD, momentum, Adam and AdamW against `torch.optim` after 10 steps, on floats, NumPy arrays and a small `Tensor` network;
- `clip_grad_norm` and the loss functions against PyTorch;
- the formula parser against a list of unsafe and malformed inputs;
- the backward-pass trace against `backward()`, over a range of formulas covering every operation;
- tensor `MLP` outputs and gradients against an equivalent `torch.nn` model, and parameter counts against `torch.nn`;
- the 3-class spiral reaching at least 95% accuracy, and every loss and optimizer learning the moons;
- each diagnostic firing on a deliberately broken network (deep sigmoid, tiny or huge initialization, dead ReLUs, NaN) and staying quiet on healthy ones;
- every "break it" preset triggering its warning, and the one-click fix attached to that warning clearing it, on more than one seed;
- Adam reaching 95% accuracy before Momentum, and Momentum before SGD, in the default optimizer race;
- the training API driven entirely through the same JSON calls the browser makes;
- the benchmark's three engines computing identical losses from identical weights before anything is timed.

CI runs the Python tests, lint, and the web type-check and build on every push.

## Development

```bash
# Python
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # tests compare against PyTorch
pip install -e ".[dev]"
pytest
ruff check .
python bench/run.py    # benchmarks, about 5 minutes (see docs/bench/)

# Playground (needs Node 22+)
cd web
nvm use            # reads .nvmrc
npm ci
npm run dev        # builds the wheel, then serves http://localhost:5173
```

After editing Python code, run `npm run wheel` and refresh the page to pick up the change.

## What it deliberately isn't

- **Not a framework.** No GPU, no transformers, no `float32`. It's a small engine you can read end to end, and the benchmark above is honest about where PyTorch is faster.
- **Not a backend.** The whole app is static files; nothing you type leaves your browser. The only downloads are the app itself and Pyodide, which loads from the jsDelivr CDN on first visit.

Release notes are in [CHANGELOG.md](CHANGELOG.md).

## Credits

Built while working through Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), and based on the design of his [micrograd](https://github.com/karpathy/micrograd). The engine, tests, formula parser, backward-pass tracer and playground are new work on top of that foundation.

## License

MIT. See [LICENSE](LICENSE).
