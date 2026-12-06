"""Shared helpers for comparing against PyTorch and finite differences."""

import pytest

torch = pytest.importorskip("torch")

TOL = 1e-9


def t64(x, requires_grad=True):
    """A float64 torch scalar/tensor. (``torch.Tensor([x]).double()`` would round via float32.)"""
    return torch.tensor(x, dtype=torch.float64, requires_grad=requires_grad)


def numeric_grad(f, xs, h=1e-6):
    """Central finite-difference gradient of ``f(*xs)`` with respect to each float in ``xs``."""
    grads = []
    for i in range(len(xs)):
        up = list(xs)
        down = list(xs)
        up[i] += h
        down[i] -= h
        grads.append((f(*up) - f(*down)) / (2 * h))
    return grads
