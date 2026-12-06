"""A scalar-valued reverse-mode autodiff engine.

Each ``Value`` holds a number plus the links needed to backpropagate through the
computation that produced it. Operations build a graph dynamically; calling
``backward()`` on the result fills in ``grad`` on every node that contributed.
"""

from __future__ import annotations

import math


class Value:
    """A scalar that remembers how it was computed.

    Attributes:
        data: the number itself.
        grad: d(output)/d(this value), filled in by ``backward()`` on the output.
        label: optional name, shown when the graph is drawn.
    """

    def __init__(self, data, _children=(), _op="", label=""):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        # Operands in the order they were given. Kept alongside the set because
        # explaining a backward step needs to know which operand is which.
        self._children = tuple(_children)
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        return f"Value(data={self.data})"

    # ---- arithmetic -----------------------------------------------------------------

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only int/float powers are supported"
        out = Value(self.data**other, (self,), f"**{other}")

        def _backward():
            self.grad += (other * self.data ** (other - 1)) * out.grad

        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        return self * other**-1

    # Reflected versions: called for ``2 + v``, ``2 - v`` etc. when the left side is a plain number.
    def __radd__(self, other):
        return self + other

    def __rsub__(self, other):
        return (-self) + other

    def __rmul__(self, other):
        return self * other

    def __rtruediv__(self, other):
        return other * self**-1

    # ---- nonlinearities -------------------------------------------------------------

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1 - t**2) * out.grad

        out._backward = _backward
        return out

    def exp(self):
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward():
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(self.data if self.data > 0 else 0.0, (self,), "relu")

        def _backward():
            self.grad += (out.data > 0) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self):
        x = self.data
        # Split on sign so exp() never sees a large positive argument.
        if x >= 0:
            s = 1.0 / (1.0 + math.exp(-x))
        else:
            e = math.exp(x)
            s = e / (1.0 + e)
        out = Value(s, (self,), "sigmoid")

        def _backward():
            self.grad += s * (1 - s) * out.grad

        out._backward = _backward
        return out

    # ---- backpropagation ------------------------------------------------------------

    def topological_order(self):
        """All nodes reachable from ``self``, each placed after the nodes it depends on.

        Iterative on purpose: a long chain of operations would overflow Python's
        recursion limit (and the much smaller stack available inside WebAssembly).
        """
        order = []
        visited = {id(self)}
        stack = [(self, iter(self._children))]
        while stack:
            node, children = stack[-1]
            for child in children:
                if id(child) not in visited:
                    visited.add(id(child))
                    stack.append((child, iter(child._children)))
                    break
            else:
                order.append(node)
                stack.pop()
        return order

    def backward(self):
        """Fill in ``grad`` on every node that contributed to ``self``.

        Gradients accumulate into existing ``grad`` values, so zero them before
        calling this again on a graph you reuse (``Module.zero_grad`` does this).
        """
        order = self.topological_order()
        self.grad = 1.0
        for node in reversed(order):
            node._backward()
