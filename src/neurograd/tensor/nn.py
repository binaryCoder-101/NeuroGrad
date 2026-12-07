"""Neural network layers on top of :class:`~neurograd.tensor.Tensor`.

The scalar ``MLP`` builds one ``Value`` per weight. Here a layer is one matrix
multiply over a whole batch: ``x @ W + b`` with ``x`` of shape ``(batch, nin)``.

Activation layers remember their last output, so :mod:`neurograd.diagnostics`
can tell which units are dead (ReLU) or saturated (tanh, sigmoid).
"""

from __future__ import annotations

import numpy as np

from neurograd.tensor.tensor import Tensor

INITS = ("default", "xavier", "he", "too_small", "too_large")
ACTIVATIONS = ("tanh", "relu", "sigmoid")

# The deliberately bad schemes, as fixed standard deviations that ignore layer size.
TOO_SMALL_STD = 0.01
TOO_LARGE_STD = 3.0


class Module:
    def parameters(self) -> list[Tensor]:
        return []

    def zero_grad(self):
        for p in self.parameters():
            p.grad = np.zeros_like(p.data)

    def __call__(self, x) -> Tensor:
        return self.forward(x if isinstance(x, Tensor) else Tensor(x))

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError


class Linear(Module):
    """``x @ weight + bias``, with ``weight`` of shape ``(nin, nout)``.

    ``init`` picks the starting weights:

    - ``"default"``: uniform in ``±1/sqrt(nin)`` for weights and bias, as in
      ``torch.nn.Linear``.
    - ``"xavier"``: normal with variance ``2 / (nin + nout)``, zero bias. Suits tanh
      and sigmoid.
    - ``"he"``: normal with variance ``2 / nin``, zero bias. Suits ReLU, which zeroes
      about half its inputs.
    - ``"too_small"`` / ``"too_large"``: fixed standard deviation 0.01 / 3.0, whatever the
      layer size. Broken on purpose, to show vanishing and exploding signals.
    """

    def __init__(self, nin: int, nout: int, init: str = "default", rng=None):
        if init not in INITS:
            raise ValueError(f"init must be one of {INITS}, got {init!r}")
        rng = rng if rng is not None else np.random.default_rng(0)
        self.nin, self.nout, self.init = nin, nout, init
        if init == "default":
            bound = 1 / np.sqrt(nin)
            w = rng.uniform(-bound, bound, (nin, nout))
            b = rng.uniform(-bound, bound, nout)
        else:
            std = {
                "xavier": np.sqrt(2 / (nin + nout)),
                "he": np.sqrt(2 / nin),
                "too_small": TOO_SMALL_STD,
                "too_large": TOO_LARGE_STD,
            }[init]
            w = rng.normal(0.0, std, (nin, nout))
            b = np.zeros(nout)
        self.weight = Tensor(w, requires_grad=True, label="weight")
        self.bias = Tensor(b, requires_grad=True, label="bias")

    def forward(self, x):
        return x @ self.weight + self.bias

    def parameters(self):
        return [self.weight, self.bias]

    def __repr__(self):
        return f"Linear({self.nin}, {self.nout})"


class _Activation(Module):
    name = ""

    def __init__(self):
        self.last_output: np.ndarray | None = None

    def forward(self, x):
        out = getattr(x, self.name)()
        self.last_output = out.data
        return out

    def __repr__(self):
        return f"{type(self).__name__}()"


class Tanh(_Activation):
    name = "tanh"


class ReLU(_Activation):
    name = "relu"


class Sigmoid(_Activation):
    name = "sigmoid"


_ACTIVATION_CLASSES = {"tanh": Tanh, "relu": ReLU, "sigmoid": Sigmoid}


class Sequential(Module):
    """Layers applied one after another."""

    def __init__(self, *layers: Module):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def __getitem__(self, i):
        return self.layers[i]

    def __len__(self):
        return len(self.layers)

    def __iter__(self):
        return iter(self.layers)

    def __repr__(self):
        inner = ", ".join(repr(layer) for layer in self.layers)
        return f"{type(self).__name__}({inner})"


class MLP(Sequential):
    """``Linear`` layers with an activation between each pair; the last layer is linear.

    >>> model = MLP(2, [16, 16, 3], activation="relu", init="he", seed=0)
    >>> logits = model(X)          # X: (batch, 2) -> logits: (batch, 3)
    """

    def __init__(
        self,
        nin: int,
        nouts: list[int],
        activation: str = "tanh",
        init: str = "default",
        seed: int = 0,
    ):
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}")
        if not nouts:
            raise ValueError("nouts needs at least one layer size")
        rng = np.random.default_rng(seed)
        sizes = [nin, *nouts]
        layers: list[Module] = []
        for i in range(len(nouts)):
            layers.append(Linear(sizes[i], sizes[i + 1], init=init, rng=rng))
            if i < len(nouts) - 1:
                layers.append(_ACTIVATION_CLASSES[activation]())
        super().__init__(*layers)
        self.activation = activation
