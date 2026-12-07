"""Every Tensor operation against PyTorch: values and gradients, float64, to 1e-9."""

import subprocess
import sys

import numpy as np
import pytest

from conftest import check_against_torch, numeric_grad_array, torch
from neurograd import Value
from neurograd.tensor import Tensor, is_grad_enabled, no_grad

rng = np.random.default_rng(0)


def r(*shape):
    return rng.standard_normal(shape)


def pos(*shape):
    """Strictly positive values, for log, division and fractional powers."""
    return rng.uniform(0.5, 2.0, shape)


def away_from_zero(*shape):
    """No values near 0, so relu's kink never sits inside a comparison."""
    x = rng.uniform(0.2, 2.0, shape)
    return x * rng.choice([-1.0, 1.0], shape)


ELEMENTWISE = [
    ("add", lambda a, b: a + b, lambda a, b: a + b, (r(3, 4), r(3, 4))),
    ("sub", lambda a, b: a - b, lambda a, b: a - b, (r(3, 4), r(3, 4))),
    ("mul", lambda a, b: a * b, lambda a, b: a * b, (r(3, 4), r(3, 4))),
    ("div", lambda a, b: a / b, lambda a, b: a / b, (r(3, 4), pos(3, 4))),
    ("neg", lambda a: -a, lambda a: -a, (r(3, 4),)),
    ("pow2", lambda a: a**2, lambda a: a**2, (r(3, 4),)),
    ("pow3", lambda a: a**3, lambda a: a**3, (r(3, 4),)),
    ("pow_neg1", lambda a: a**-1, lambda a: a**-1, (pos(3, 4),)),
    ("pow_half", lambda a: a**0.5, lambda a: a**0.5, (pos(3, 4),)),
    ("radd", lambda a: 2.5 + a, lambda a: 2.5 + a, (r(3, 4),)),
    ("rsub", lambda a: 2.5 - a, lambda a: 2.5 - a, (r(3, 4),)),
    ("rmul", lambda a: 2.5 * a, lambda a: 2.5 * a, (r(3, 4),)),
    ("rtruediv", lambda a: 2.5 / a, lambda a: 2.5 / a, (pos(3, 4),)),
    ("tanh", lambda a: a.tanh(), torch.tanh, (r(3, 4),)),
    ("exp", lambda a: a.exp(), torch.exp, (r(3, 4),)),
    ("log", lambda a: a.log(), torch.log, (pos(3, 4),)),
    ("relu", lambda a: a.relu(), torch.relu, (away_from_zero(3, 4),)),
    ("sigmoid", lambda a: a.sigmoid(), torch.sigmoid, (r(3, 4) * 5,)),
    (
        "sigmoid_extreme",
        lambda a: a.sigmoid(),
        torch.sigmoid,
        (np.array([-800.0, -30, 0, 30, 800]),),
    ),
    (
        "softplus",
        lambda a: a.softplus(),
        lambda a: torch.logaddexp(torch.zeros_like(a), a),
        (np.array([-800.0, -30, -1, 0, 1, 30, 800]),),
    ),
]

MATMUL = [
    ("2d@2d", (r(3, 4), r(4, 5))),
    ("1d@2d", (r(4), r(4, 5))),
    ("2d@1d", (r(3, 4), r(4))),
    ("1d@1d", (r(4), r(4))),
]

REDUCTIONS = [
    ("sum_all", lambda a: a.sum(), lambda a: a.sum(), (r(3, 4),)),
    ("sum_axis0", lambda a: a.sum(axis=0), lambda a: a.sum(dim=0), (r(3, 4),)),
    (
        "sum_axis1_keep",
        lambda a: a.sum(axis=1, keepdims=True),
        lambda a: a.sum(dim=1, keepdim=True),
        (r(3, 4),),
    ),
    ("sum_neg_axis", lambda a: a.sum(axis=-1), lambda a: a.sum(dim=-1), (r(2, 3, 4),)),
    ("sum_two_axes", lambda a: a.sum(axis=(0, 2)), lambda a: a.sum(dim=(0, 2)), (r(2, 3, 4),)),
    ("mean_all", lambda a: a.mean(), lambda a: a.mean(), (r(3, 4),)),
    ("mean_axis0", lambda a: a.mean(axis=0), lambda a: a.mean(dim=0), (r(3, 4),)),
    (
        "mean_keep",
        lambda a: a.mean(axis=1, keepdims=True),
        lambda a: a.mean(dim=1, keepdim=True),
        (r(3, 4),),
    ),
    ("max_all", lambda a: a.max(), lambda a: torch.amax(a), (r(3, 4),)),
    ("max_axis1", lambda a: a.max(axis=1), lambda a: torch.amax(a, dim=1), (r(3, 4),)),
    (
        "max_keep",
        lambda a: a.max(axis=0, keepdims=True),
        lambda a: torch.amax(a, dim=0, keepdim=True),
        (r(3, 4),),
    ),
    (
        "max_ties_share",
        lambda a: a.max(axis=1),
        lambda a: torch.amax(a, dim=1),
        (np.array([[1.0, 3.0, 3.0], [2.0, 2.0, 2.0]]),),
    ),
]

SHAPE_OPS = [
    ("reshape", lambda a: a.reshape(4, 3), lambda a: a.reshape(4, 3), (r(3, 4),)),
    ("reshape_tuple", lambda a: a.reshape((2, 6)), lambda a: a.reshape((2, 6)), (r(3, 4),)),
    ("transpose", lambda a: a.T, lambda a: a.T, (r(3, 4),)),
    ("index_row", lambda a: a[1], lambda a: a[1], (r(3, 4),)),
    ("index_slice", lambda a: a[:, 1:3], lambda a: a[:, 1:3], (r(3, 4),)),
    ("index_repeated", lambda a: a[[0, 0, 2]], lambda a: a[[0, 0, 2]], (r(3, 4),)),
    (
        "index_pairs",
        lambda a: a[np.arange(3), np.array([2, 0, 2])],
        lambda a: a[torch.arange(3), torch.tensor([2, 0, 2])],
        (r(3, 4),),
    ),
]

ALL = ELEMENTWISE + REDUCTIONS + SHAPE_OPS


@pytest.mark.parametrize("name,fn,tfn,arrays", ALL, ids=[c[0] for c in ALL])
def test_matches_pytorch(name, fn, tfn, arrays):
    check_against_torch(fn, tfn, *arrays)


@pytest.mark.parametrize("name,arrays", MATMUL, ids=[c[0] for c in MATMUL])
def test_matmul_matches_pytorch(name, arrays):
    check_against_torch(lambda a, b: a @ b, lambda a, b: a @ b, *arrays)


def test_rmatmul_with_plain_array():
    a, w = r(3, 4), r(4, 2)
    check_against_torch(lambda t: a @ t, lambda t: torch.tensor(a) @ t, w)


def test_composite_matches_finite_differences():
    """A small network-shaped function, checked without PyTorch."""
    x, w, b = r(5, 3), r(3, 4), r(4)

    def f(x_, w_, b_):
        h = (Tensor(x_) @ Tensor(w_) + Tensor(b_)).tanh()
        return ((h * h).mean(axis=0) / (1 + h.max())).sum().item()

    tx, tw, tb = (Tensor(a, requires_grad=True) for a in (x, w, b))
    h = (tx @ tw + tb).tanh()
    ((h * h).mean(axis=0) / (1 + h.max())).sum().backward()
    for ours, numeric in zip((tx.grad, tw.grad, tb.grad), numeric_grad_array(f, [x, w, b])):
        np.testing.assert_allclose(ours, numeric, atol=1e-6)


def test_reused_tensor_accumulates():
    a = Tensor(r(3), requires_grad=True)
    (a * a + a).sum().backward()
    np.testing.assert_allclose(a.grad, 2 * a.data + 1)


def test_one_element_tensor_matches_value():
    """The same expression in both engines gives the same gradients."""
    inputs = {"a": 0.7, "b": -1.3, "c": 0.4}

    def expr(a, b, c):
        return ((a * b + c).tanh() / (a * a + 1) + (b**2).exp() - c.relu()) * c.sigmoid()

    vals = {k: Value(v) for k, v in inputs.items()}
    expr(**vals).backward()
    tens = {k: Tensor(v, requires_grad=True) for k, v in inputs.items()}
    out = expr(**tens)
    out.backward()
    for k in inputs:
        assert tens[k].grad.item() == pytest.approx(vals[k].grad, abs=1e-12)


def test_constants_get_no_gradient():
    x = Tensor(r(2, 2))  # data, not a parameter
    w = Tensor(r(2, 2), requires_grad=True)
    (x @ w).sum().backward()
    assert x.grad is None
    assert w.grad.shape == (2, 2)


def test_result_requires_grad_only_if_an_input_does():
    a, b = Tensor(r(2)), Tensor(r(2), requires_grad=True)
    assert not (a + a).requires_grad
    assert (a + b).requires_grad


def test_no_grad_builds_no_graph():
    w = Tensor(r(2, 2), requires_grad=True)
    with no_grad():
        assert not is_grad_enabled()
        y = (w @ w).tanh()
    assert is_grad_enabled()
    assert not y.requires_grad and y._children == ()


def test_no_grad_restores_state_after_error():
    with pytest.raises(ZeroDivisionError), no_grad():
        raise ZeroDivisionError
    assert is_grad_enabled()


def test_deep_chain_does_not_hit_recursion_limit():
    x = Tensor(np.ones(3), requires_grad=True)
    y = x
    for _ in range(5000):
        y = y + 1
    y.sum().backward()
    np.testing.assert_allclose(x.grad, np.ones(3))


def test_backward_needs_explicit_grad_for_non_scalars():
    y = Tensor(r(3), requires_grad=True) * 2
    with pytest.raises(RuntimeError, match="explicit grad"):
        y.backward()
    y.backward(np.ones(3))


def test_backward_on_constant_raises():
    with pytest.raises(RuntimeError, match="doesn't require grad"):
        Tensor(1.0).backward()


def test_errors():
    t = Tensor(r(2, 2), requires_grad=True)
    with pytest.raises(TypeError, match="exponents"):
        t ** Tensor(2.0)
    with pytest.raises(ValueError, match="1-D and 2-D"):
        Tensor(r(2, 2, 2)) @ t
    with pytest.raises(TypeError, match="not a Tensor"):
        t[Tensor([0])]


def test_numpy_scalar_and_array_on_the_left():
    t = Tensor(r(3), requires_grad=True)
    out = np.float64(2.0) * t + np.ones(3)
    assert isinstance(out, Tensor)
    out.sum().backward()
    np.testing.assert_allclose(t.grad, 2.0)


def test_data_is_copied_float64():
    source = np.array([1, 2, 3])
    t = Tensor(source)
    source[0] = 99
    assert t.data.dtype == np.float64 and t.data[0] == 1.0


def test_importing_neurograd_does_not_load_numpy():
    """The browser playground imports neurograd without NumPy installed."""
    code = "import sys, neurograd, neurograd.web_api; print('numpy' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
