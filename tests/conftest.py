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


def check_against_torch(fn, tfn, *arrays, tol=TOL):
    """Run ``fn`` on Tensors and ``tfn`` on torch tensors; compare values and gradients.

    The output is multiplied by fixed random weights before summing, so every output
    element sends a different gradient back (a plain ``.sum()`` would hide bugs that
    mix up which element gets which gradient).
    """
    import numpy as np

    from neurograd.tensor import Tensor

    ours = [Tensor(a, requires_grad=True) for a in arrays]
    out = fn(*ours)
    weights = np.random.default_rng(1234).standard_normal(out.shape)
    (out * Tensor(weights)).sum().backward()

    theirs = [torch.tensor(np.asarray(a, dtype=np.float64), requires_grad=True) for a in arrays]
    tout = tfn(*theirs)
    (tout * torch.tensor(weights)).sum().backward()

    assert out.shape == tuple(tout.shape), f"shape {out.shape} != torch {tuple(tout.shape)}"
    np.testing.assert_allclose(out.data, tout.detach().numpy(), atol=tol, rtol=0)
    for i, (o, t) in enumerate(zip(ours, theirs)):
        expected = np.zeros_like(o.data) if t.grad is None else t.grad.numpy()
        np.testing.assert_allclose(o.grad, expected, atol=tol, rtol=0, err_msg=f"input {i} grad")


def numeric_grad_array(f, arrays, h=1e-6):
    """Central finite differences of scalar ``f(*arrays)`` for every element of every array."""
    import numpy as np

    grads = []
    for i, a in enumerate(arrays):
        g = np.zeros_like(a)
        for idx in np.ndindex(a.shape):
            up = [x.copy() for x in arrays]
            down = [x.copy() for x in arrays]
            up[i][idx] += h
            down[i][idx] -= h
            g[idx] = (f(*up) - f(*down)) / (2 * h)
        grads.append(g)
    return grads
