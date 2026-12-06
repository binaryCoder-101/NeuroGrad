"""Optimizers and gradient clipping.

Written once for both engines. A parameter is any object with ``.data`` and
``.grad`` attributes that are either floats (``Value``) or NumPy arrays
(``Tensor``). The update formulas are the same either way, and optimizer state is
created from ``p.data`` so it automatically has the right type and shape.
"""

from __future__ import annotations

from collections.abc import Iterable


def _zeros_like(x):
    # "+ 0.0" turns the -0.0 that "x * 0.0" gives for negative x into a plain 0.0.
    return x * 0.0 + 0.0


def _sum_of_squares(g) -> float:
    sq = g * g
    return float(sq.sum()) if hasattr(sq, "sum") else float(sq)


class Optimizer:
    def __init__(self, params: Iterable):
        self.params = list(params)

    def zero_grad(self):
        for p in self.params:
            p.grad = _zeros_like(p.data)

    def step(self):
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic gradient descent, optionally with momentum and (coupled) L2 weight decay.

    With momentum ``m``: ``buf = m * buf + grad``; ``p -= lr * buf``.
    """

    def __init__(self, params, lr: float = 0.01, momentum: float = 0.0, weight_decay: float = 0.0):
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self._buf = [_zeros_like(p.data) for p in self.params]

    def step(self):
        for i, p in enumerate(self.params):
            g = p.grad
            if self.weight_decay:
                g = g + self.weight_decay * p.data
            if self.momentum:
                self._buf[i] = self.momentum * self._buf[i] + g
                g = self._buf[i]
            p.data = p.data - self.lr * g


class Adam(Optimizer):
    """Adam, with optional decoupled weight decay (AdamW) when ``weight_decay > 0``."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        super().__init__(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self._m = [_zeros_like(p.data) for p in self.params]
        self._v = [_zeros_like(p.data) for p in self.params]

    def step(self):
        self.t += 1
        bias1 = 1 - self.beta1**self.t
        bias2 = 1 - self.beta2**self.t
        for i, p in enumerate(self.params):
            g = p.grad
            data = p.data
            if self.weight_decay:
                data = data * (1 - self.lr * self.weight_decay)
            self._m[i] = self.beta1 * self._m[i] + (1 - self.beta1) * g
            self._v[i] = self.beta2 * self._v[i] + (1 - self.beta2) * (g * g)
            denom = (self._v[i] ** 0.5) / (bias2**0.5) + self.eps
            p.data = data - (self.lr / bias1) * self._m[i] / denom


def clip_grad_norm(params: Iterable, max_norm: float) -> float:
    """Scale gradients in place so their combined L2 norm is at most ``max_norm``.

    Returns the norm *before* clipping, which is the number worth watching.
    """
    params = list(params)
    total_norm = sum(_sum_of_squares(p.grad) for p in params) ** 0.5
    coef = min(1.0, max_norm / (total_norm + 1e-6))
    for p in params:
        p.grad = p.grad * coef
    return total_norm
