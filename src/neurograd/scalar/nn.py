"""Neurons, layers and multi-layer perceptrons built from ``Value`` nodes."""

from __future__ import annotations

import random

from neurograd.scalar.engine import Value

_ACTIVATIONS = {
    "tanh": lambda v: v.tanh(),
    "relu": lambda v: v.relu(),
    "sigmoid": lambda v: v.sigmoid(),
    "linear": lambda v: v,
}


class Module:
    """Base class: anything with trainable parameters."""

    def parameters(self) -> list[Value]:
        return []

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0


class Neuron(Module):
    """``activation(w . x + b)`` with weights drawn uniformly from [-1, 1]."""

    def __init__(self, nin: int, activation: str = "tanh", rng: random.Random | None = None):
        if activation not in _ACTIVATIONS:
            raise ValueError(
                f"unknown activation {activation!r}; choose from {sorted(_ACTIVATIONS)}"
            )
        rng = rng or random.Random()
        self.w = [Value(rng.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0.0)
        self.activation = activation

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return _ACTIVATIONS[self.activation](act)

    def parameters(self):
        return self.w + [self.b]


class Layer(Module):
    def __init__(
        self, nin: int, nout: int, activation: str = "tanh", rng: random.Random | None = None
    ):
        self.neurons = [Neuron(nin, activation, rng) for _ in range(nout)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP(Module):
    """Fully connected network.

    Hidden layers use ``activation``; the output layer is linear, so the network
    returns raw scores (apply ``sigmoid`` yourself if you want probabilities).

    Args:
        nin: number of input features.
        nouts: sizes of each layer, e.g. ``[16, 16, 1]``.
        activation: ``"tanh"``, ``"relu"`` or ``"sigmoid"`` for the hidden layers.
        seed: makes initialisation reproducible.
    """

    def __init__(self, nin: int, nouts: list[int], activation: str = "tanh", seed: int | None = 0):
        rng = random.Random(seed)
        sizes = [nin] + list(nouts)
        last = len(nouts) - 1
        self.layers = [
            Layer(sizes[i], sizes[i + 1], activation if i < last else "linear", rng)
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
            if not isinstance(x, list):
                x = [x]
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
