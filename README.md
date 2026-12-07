# NeuroGrad

**Watch backpropagation happen, one node at a time.**
A from-scratch autograd engine and neural network library in pure Python, with an interactive playground that runs the real engine in your browser.

### ▶ [Live demo: neurograd.netlify.app](https://neurograd.netlify.app/)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/screenshot-dark.png">
    <img alt="NeuroGrad Playground: a computation graph mid-backward-pass, with the chain-rule arithmetic for the current step" src="docs/screenshot-light.png" width="900">
  </picture>
</p>

## The playground

Type a formula, and NeuroGrad draws its computation graph. Then step through the backward pass and watch the chain rule fill in every gradient.

- **Step, back, play** through backpropagation, one node at a time (keyboard: `←` `→` `Space`).
- **See the arithmetic.** Every step shows the exact update, for example `x1.grad += w1 × (x1 * w1).grad = −3.0 × 0.5 = −1.5`, and flags when a gradient *accumulates* because a value is used more than once.
- **Drag an input** and the gradients update live.
- **Six worked examples**, grouped as *Basics*, *Inside an LLM* and *Training problems*:
  - **Next-token loss:** softmax + cross-entropy, the loss language models train on. The gradient comes out as exactly *probability − target*.
  - **Attention:** one query attending to two tokens, in scalars.
  - **Vanishing gradients** vs. **Residual connection:** the same saturated network with and without a shortcut, showing why transformers use residual connections.
  - **Dead ReLU**, plus the single neuron from micrograd.
- Light and dark themes, and shareable links that reproduce exactly what you're looking at.

There is no server. The Python engine is compiled to WebAssembly ([Pyodide](https://pyodide.org)) and runs locally in your browser. It's the same package you can `pip install`, not a JavaScript copy of it.

## Use it as a library

```bash
pip install git+https://github.com/binaryCoder-101/NeuroGrad.git
```

Operations on `Value` objects build a computation graph. `backward()` walks it in reverse and applies the chain rule:

```python
from neurograd import Value

a, b = Value(2.0), Value(3.0)
c = a * b + a      # a is used twice, so its gradient accumulates
c.backward()

print(a.grad)      # 4.0  (b + 1)
print(b.grad)      # 2.0  (a)
```

Train a small network on the two-moons dataset:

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

The tensor engine does the same with whole NumPy arrays, including broadcasting. Here is the loss every language model trains on, for one prediction over three candidate tokens:

```python
from neurograd.tensor import Tensor
from neurograd.tensor import functional as F

logits = Tensor([[2.0, 1.0, 0.1]], requires_grad=True)   # scores for 3 candidate tokens
loss = F.cross_entropy(logits, [0])                        # token 0 is correct
loss.backward()

print(round(loss.item(), 4))   # 0.417
print(logits.grad.round(3))    # [[-0.341  0.242  0.099]]  = probability - target
```

### What's included

| Module | Contents |
|---|---|
| `neurograd.Value` | Scalar autograd node: `+ - * / **`, `tanh`, `exp`, `log`, `relu`, `sigmoid`. Backward pass is iterative, so very deep graphs don't hit the recursion limit. |
| `neurograd.MLP` | `Neuron`, `Layer`, and a seeded multi-layer perceptron (`tanh`, `relu` or `sigmoid` hidden layers). |
| `neurograd.scalar.losses` | `mse`, `hinge`, `binary_cross_entropy`, L2 regularization. |
| `neurograd.optim` | `SGD` (momentum, weight decay), `Adam` / AdamW, `clip_grad_norm`. One implementation works for both engines. |
| `neurograd.tensor` | NumPy-backed `Tensor` with broadcasting: `+ - * / **`, `@`, `sum`/`mean`/`max` over axes, `reshape`, `.T`, indexing, `tanh`, `exp`, `log`, `relu`, `sigmoid`, `softplus`, and a `no_grad()` context. |
| `neurograd.tensor.functional` | `softmax`, `log_softmax` (log-sum-exp), `cross_entropy`, `binary_cross_entropy_with_logits`, `mse`, `hinge`. Stable for logits in the thousands. |
| `neurograd.data` | Seeded `make_moons`, `make_circles`, `make_spiral`, `make_xor`. |
| `neurograd.expr`, `neurograd.viz` | Formula parser and backward-pass tracer behind the playground. |

## How it works

```
┌──────────────────────────── Browser ─────────────────────────────┐
│                                                                  │
│   UI (Svelte)                    Web Worker                      │
│   ───────────────                ────────────────────────        │
│   graph view            ◄─ JSON ─►  Pyodide (Python in WASM)     │
│   sliders, controls                   └─ neurograd package       │
│   explanations                           (the same wheel as pip) │
└──────────────────────────────────────────────────────────────────┘
        Static files on Netlify. No backend, no database.
```

- **All the math is in Python.** `neurograd.web_api` is the only entry point the UI calls. It takes and returns JSON, and the UI only draws what it receives.
- **Formulas are parsed, never executed.** The parser walks Python's `ast` against an allow-list (numbers, names, `+ - * / **`, and five functions). Anything else is rejected with an error pointing at the line and column. `eval` is never used.
- **The backward pass is recorded as data.** `backward_trace` replays backpropagation node by node and records, per step, the local derivative, its formula and each gradient before and after. That is what lets the UI step backward as well as forward.
- **Built as a wheel.** The build packages `neurograd` into a wheel that the page installs into Pyodide at startup.

Stack: Python (the scalar engine uses only the standard library; the tensor engine uses NumPy), Svelte 5, Vite, Tailwind CSS, Cytoscape.js.

## Testing

Every operation, loss and optimizer in both engines is checked against PyTorch in `float64` to within `1e-9`, and the operations are also checked against finite differences:

- value and gradient for every `Value` operation, plus node reuse, diamond-shaped graphs and a 5,000-step chain;
- value and gradient for every `Tensor` operation, with each output element weighted differently so a misrouted gradient can't hide; every binary operation across a set of broadcasting shape pairs in both operand orders; `cross_entropy` with logits around 1000;
- SGD, momentum, Adam and AdamW against `torch.optim` after 10 steps, on floats, NumPy arrays and a small `Tensor` network;
- `clip_grad_norm` and the loss functions against PyTorch;
- the formula parser against a list of unsafe and malformed inputs;
- the backward-pass trace against `backward()`, over a range of formulas covering every operation.

CI runs the Python tests, lint, and the web type-check and build on every push.

## Development

```bash
# Python
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # tests compare against PyTorch
pip install -e ".[dev]"
pytest
ruff check .

# Playground (needs Node 22+)
cd web
nvm use            # reads .nvmrc
npm ci
npm run dev        # builds the wheel, then serves http://localhost:5173
```

After editing Python code, run `npm run wheel` and refresh the page to pick up the change.

## Roadmap

The playground currently covers the scalar engine. Next:

- [x] **Tensor engine:** a NumPy-backed `Tensor` with broadcasting, matmul, softmax and cross-entropy, tested against PyTorch the same way.
- [ ] **Training mode:** train a small MLP on 2D datasets and watch the decision boundary and loss update live.
- [ ] **Gradient health:** per-layer diagnostics for vanishing and exploding gradients and dead ReLUs, with one-click fixes.
- [ ] **Optimizer race:** SGD, momentum and Adam training the same network side by side.
- [ ] **Benchmarks:** scalar vs. tensor engine vs. PyTorch across model sizes, including where each one wins.

## Credits

Built while working through Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), and based on the design of his [micrograd](https://github.com/karpathy/micrograd). The engine, tests, formula parser, backward-pass tracer and playground are new work on top of that foundation.
