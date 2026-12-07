"""A NumPy-backed tensor with reverse-mode automatic differentiation.

Same idea as the scalar ``Value`` engine, one level up: each node holds a whole
array, and each operation's backward pass works on whole arrays at once. The new
difficulty is broadcasting. When NumPy stretches an input to match a bigger shape,
that input was effectively used many times, so its gradient has to be summed back
down to the input's original shape. Every broadcasting operation does that through
:func:`unbroadcast`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import numpy as np

from neurograd.graph import topological_order

_grad_enabled = True


@contextlib.contextmanager
def no_grad() -> Iterator[None]:
    """Run operations without building a graph (faster, for inference only).

    >>> with no_grad():
    ...     predictions = model(grid)   # no backward pass needed
    """
    global _grad_enabled
    previous = _grad_enabled
    _grad_enabled = False
    try:
        yield
    finally:
        _grad_enabled = previous


def is_grad_enabled() -> bool:
    return _grad_enabled


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum ``grad`` back down to ``shape``, undoing NumPy broadcasting.

    Broadcasting can (1) add leading axes and (2) stretch axes of size 1. A value
    that was broadcast was used in several places, so its gradient is the sum of
    the gradients from all of them.
    """
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def _as_tensor(x) -> Tensor:
    return x if isinstance(x, Tensor) else Tensor(x)


def _accumulate(t: Tensor, grad: np.ndarray):
    """Add ``grad`` into ``t.grad``, reduced to ``t``'s shape. Constants are skipped."""
    if t.requires_grad:
        t.grad += unbroadcast(grad, t.data.shape)


class Tensor:
    """An n-dimensional array of float64 that records how it was computed.

    Args:
        data: anything ``np.array`` accepts. It is copied and stored as float64.
        requires_grad: whether ``backward()`` should fill in ``grad`` for this tensor.
            Set it on parameters; leave it off for data.

    Results of operations require a gradient when any of their inputs do (unless
    created under :func:`no_grad`).
    """

    # Make NumPy hand mixed operations like ``np_array * tensor`` to our reflected
    # methods (``__rmul__``) instead of trying to treat the tensor as an array.
    __array_ufunc__ = None

    def __init__(self, data, requires_grad: bool = False, _children=(), _op: str = "", label=""):
        if isinstance(data, Tensor):
            data = data.data
        self.data = np.array(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = np.zeros_like(self.data) if requires_grad else None
        self._backward = lambda: None
        self._children = tuple(_children)
        self._op = _op
        self.label = label

    @staticmethod
    def _make(data, children, op) -> Tensor:
        """Wrap an operation's output, linking it into the graph only if a gradient is needed."""
        if _grad_enabled and any(c.requires_grad for c in children):
            return Tensor(data, True, children, op)
        return Tensor(data)

    # ---- basics ---------------------------------------------------------------------

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    def __len__(self):
        return len(self.data)

    def __repr__(self):
        body = np.array2string(self.data, precision=4, separator=", ")
        return f"Tensor({body}{', requires_grad=True' if self.requires_grad else ''})"

    def item(self) -> float:
        return self.data.item()

    def numpy(self) -> np.ndarray:
        return self.data.copy()

    def detach(self) -> Tensor:
        """The same values, cut off from the graph."""
        return Tensor(self.data)

    # ---- arithmetic (all broadcasting) ----------------------------------------------

    def __add__(self, other):
        other = _as_tensor(other)
        out = Tensor._make(self.data + other.data, (self, other), "+")

        def _backward():
            _accumulate(self, out.grad)
            _accumulate(other, out.grad)

        out._backward = _backward
        return out

    def __sub__(self, other):
        other = _as_tensor(other)
        out = Tensor._make(self.data - other.data, (self, other), "-")

        def _backward():
            _accumulate(self, out.grad)
            _accumulate(other, -out.grad)

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = _as_tensor(other)
        out = Tensor._make(self.data * other.data, (self, other), "*")

        def _backward():
            _accumulate(self, other.data * out.grad)
            _accumulate(other, self.data * out.grad)

        out._backward = _backward
        return out

    def __truediv__(self, other):
        other = _as_tensor(other)
        out = Tensor._make(self.data / other.data, (self, other), "/")

        def _backward():
            _accumulate(self, out.grad / other.data)
            _accumulate(other, -out.grad * self.data / other.data**2)

        out._backward = _backward
        return out

    def __neg__(self):
        out = Tensor._make(-self.data, (self,), "neg")

        def _backward():
            _accumulate(self, -out.grad)

        out._backward = _backward
        return out

    def __pow__(self, exponent):
        if not isinstance(exponent, (int, float)) or isinstance(exponent, bool):
            raise TypeError("only int/float exponents are supported, e.g. t ** 2")
        out = Tensor._make(self.data**exponent, (self,), f"**{exponent}")

        def _backward():
            _accumulate(self, exponent * self.data ** (exponent - 1) * out.grad)

        out._backward = _backward
        return out

    # Reflected versions: ``2 + t``, ``2 - t``, ``array * t`` and so on.
    def __radd__(self, other):
        return _as_tensor(other) + self

    def __rsub__(self, other):
        return _as_tensor(other) - self

    def __rmul__(self, other):
        return _as_tensor(other) * self

    def __rtruediv__(self, other):
        return _as_tensor(other) / self

    def __matmul__(self, other):
        other = _as_tensor(other)
        if not (1 <= self.ndim <= 2 and 1 <= other.ndim <= 2):
            raise ValueError(
                f"matmul supports 1-D and 2-D tensors, got shapes {self.shape} and {other.shape}"
            )
        out = Tensor._make(self.data @ other.data, (self, other), "@")

        def _backward():
            # Treat 1-D operands as a row (left) or a column (right) so one
            # 2-D formula covers every case: dA = G @ B.T, dB = A.T @ G.
            a = self.data.reshape(1, -1) if self.ndim == 1 else self.data
            b = other.data.reshape(-1, 1) if other.ndim == 1 else other.data
            g = out.grad.reshape(a.shape[0], b.shape[1])
            _accumulate(self, (g @ b.T).reshape(self.shape))
            _accumulate(other, (a.T @ g).reshape(other.shape))

        out._backward = _backward
        return out

    def __rmatmul__(self, other):
        return _as_tensor(other) @ self

    # ---- reductions -----------------------------------------------------------------

    def sum(self, axis=None, keepdims: bool = False):
        out = Tensor._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward():
            # Every input element contributed once to its sum, so it gets the
            # sum's gradient: put back the reduced axes and broadcast.
            _accumulate(self, np.broadcast_to(_restore_axes(out.grad, axis, keepdims), self.shape))

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims: bool = False):
        out = Tensor._make(self.data.mean(axis=axis, keepdims=keepdims), (self,), "mean")
        count = self.data.size / max(out.data.size, 1)

        def _backward():
            g = _restore_axes(out.grad, axis, keepdims) / count
            _accumulate(self, np.broadcast_to(g, self.shape))

        out._backward = _backward
        return out

    def max(self, axis=None, keepdims: bool = False):
        """Maximum along ``axis``. Tied maxima share the gradient equally (like ``torch.amax``)."""
        out = Tensor._make(self.data.max(axis=axis, keepdims=keepdims), (self,), "max")

        def _backward():
            winners = self.data == _restore_axes(out.data, axis, keepdims)
            count = winners.sum(axis=axis, keepdims=True)
            _accumulate(self, winners * _restore_axes(out.grad, axis, keepdims) / count)

        out._backward = _backward
        return out

    # ---- shape ----------------------------------------------------------------------

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = Tensor._make(self.data.reshape(shape), (self,), "reshape")

        def _backward():
            _accumulate(self, out.grad.reshape(self.shape))

        out._backward = _backward
        return out

    @property
    def T(self):
        out = Tensor._make(self.data.T, (self,), "T")

        def _backward():
            _accumulate(self, out.grad.T)

        out._backward = _backward
        return out

    def __getitem__(self, index):
        if isinstance(index, Tensor):
            raise TypeError("index with integers, slices or NumPy arrays, not a Tensor")
        out = Tensor._make(self.data[index], (self,), "index")

        def _backward():
            # np.add.at accumulates repeated indices, e.g. t[[0, 0]] sends two
            # gradients to element 0.
            g = np.zeros_like(self.data)
            np.add.at(g, index, out.grad)
            _accumulate(self, g)

        out._backward = _backward
        return out

    # ---- elementwise nonlinearities -------------------------------------------------

    def tanh(self):
        t = np.tanh(self.data)
        out = Tensor._make(t, (self,), "tanh")

        def _backward():
            _accumulate(self, (1 - t**2) * out.grad)

        out._backward = _backward
        return out

    def exp(self):
        e = np.exp(self.data)
        out = Tensor._make(e, (self,), "exp")

        def _backward():
            _accumulate(self, e * out.grad)

        out._backward = _backward
        return out

    def log(self):
        out = Tensor._make(np.log(self.data), (self,), "log")

        def _backward():
            _accumulate(self, out.grad / self.data)

        out._backward = _backward
        return out

    def relu(self):
        out = Tensor._make(np.maximum(self.data, 0.0), (self,), "relu")

        def _backward():
            _accumulate(self, (self.data > 0) * out.grad)

        out._backward = _backward
        return out

    def sigmoid(self):
        s = _sigmoid(self.data)
        out = Tensor._make(s, (self,), "sigmoid")

        def _backward():
            _accumulate(self, s * (1 - s) * out.grad)

        out._backward = _backward
        return out

    def softplus(self):
        """``log(1 + exp(x))``, computed without overflow. Its derivative is ``sigmoid(x)``."""
        out = Tensor._make(np.logaddexp(0.0, self.data), (self,), "softplus")

        def _backward():
            _accumulate(self, _sigmoid(self.data) * out.grad)

        out._backward = _backward
        return out

    # ---- backpropagation ------------------------------------------------------------

    def topological_order(self) -> list[Tensor]:
        return topological_order(self)

    def backward(self, grad=None):
        """Fill in ``grad`` on every tensor that requires one and contributed to ``self``.

        For a scalar (single-element) output the starting gradient is 1. For other
        outputs pass ``grad`` explicitly, with the same shape as ``self``.
        Gradients accumulate, so zero them between training steps.
        """
        if not self.requires_grad:
            raise RuntimeError("this tensor doesn't require grad; nothing to backpropagate")
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError(
                    f"backward() on a tensor of shape {self.shape} needs an explicit grad; "
                    "usually you call it on a scalar loss"
                )
            grad = np.ones_like(self.data)
        self.grad = np.array(np.broadcast_to(grad, self.shape), dtype=np.float64)
        for node in reversed(topological_order(self)):
            node._backward()


def _restore_axes(x: np.ndarray, axis, keepdims: bool) -> np.ndarray:
    """Re-insert the axes a reduction removed, so ``x`` broadcasts against the input."""
    if axis is None or keepdims:
        return x
    return np.expand_dims(x, axis)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # 1 / (1 + e^-x) written as exp(-log(1 + e^-x)), which never overflows.
    return np.exp(-np.logaddexp(0.0, -x))
