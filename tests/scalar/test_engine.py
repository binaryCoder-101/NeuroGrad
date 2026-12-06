import math

import pytest

from conftest import TOL, numeric_grad, t64, torch
from neurograd import Value

# name, neurograd fn, torch fn, inputs
OPS = [
    ("add", lambda a, b: a + b, lambda a, b: a + b, (1.5, -2.25)),
    ("sub", lambda a, b: a - b, lambda a, b: a - b, (1.5, -2.25)),
    ("mul", lambda a, b: a * b, lambda a, b: a * b, (1.5, -2.25)),
    ("div", lambda a, b: a / b, lambda a, b: a / b, (1.5, -2.25)),
    ("pow", lambda a, b: a**3, lambda a, b: a**3, (1.5, 0.0)),
    ("pow_frac", lambda a, b: a**0.5, lambda a, b: a**0.5, (2.0, 0.0)),
    ("pow_neg", lambda a, b: a**-2, lambda a, b: a**-2, (1.5, 0.0)),
    ("neg", lambda a, b: -a, lambda a, b: -a, (1.5, 0.0)),
    ("radd", lambda a, b: 2 + a, lambda a, b: 2 + a, (1.5, 0.0)),
    ("rsub", lambda a, b: 2 - a, lambda a, b: 2 - a, (1.5, 0.0)),
    ("rmul", lambda a, b: 2 * a, lambda a, b: 2 * a, (1.5, 0.0)),
    ("rtruediv", lambda a, b: 2 / a, lambda a, b: 2 / a, (1.5, 0.0)),
    ("tanh", lambda a, b: a.tanh(), lambda a, b: torch.tanh(a), (0.8, 0.0)),
    ("exp", lambda a, b: a.exp(), lambda a, b: torch.exp(a), (0.8, 0.0)),
    ("log", lambda a, b: a.log(), lambda a, b: torch.log(a), (0.8, 0.0)),
    ("relu_pos", lambda a, b: a.relu(), lambda a, b: torch.relu(a), (0.8, 0.0)),
    ("relu_neg", lambda a, b: a.relu(), lambda a, b: torch.relu(a), (-0.8, 0.0)),
    ("sigmoid_pos", lambda a, b: a.sigmoid(), lambda a, b: torch.sigmoid(a), (0.8, 0.0)),
    ("sigmoid_neg", lambda a, b: a.sigmoid(), lambda a, b: torch.sigmoid(a), (-3.2, 0.0)),
    (
        "composite",
        lambda a, b: ((a * b + 3) / (a * a + 1)).tanh() + (b**2).exp() - a.relu(),
        lambda a, b: torch.tanh((a * b + 3) / (a * a + 1)) + torch.exp(b**2) - torch.relu(a),
        (0.7, -0.4),
    ),
]


@pytest.mark.parametrize("name,fn,tfn,inputs", OPS, ids=[o[0] for o in OPS])
def test_matches_pytorch(name, fn, tfn, inputs):
    a, b = (Value(x) for x in inputs)
    out = fn(a, b)
    out.backward()

    ta, tb = (t64(x) for x in inputs)
    tout = tfn(ta, tb)
    tout.backward()

    assert out.data == pytest.approx(tout.item(), abs=TOL)
    # PyTorch leaves .grad as None for inputs the function never touched.
    for mine, theirs in ((a, ta), (b, tb)):
        expected = 0.0 if theirs.grad is None else theirs.grad.item()
        assert mine.grad == pytest.approx(expected, abs=TOL)


@pytest.mark.parametrize("name,fn,tfn,inputs", OPS, ids=[o[0] for o in OPS])
def test_matches_finite_differences(name, fn, tfn, inputs):
    def f(x, y):
        return fn(Value(x), Value(y)).data

    a, b = (Value(x) for x in inputs)
    fn(a, b).backward()
    expected = numeric_grad(f, list(inputs))
    assert a.grad == pytest.approx(expected[0], abs=1e-6)
    assert b.grad == pytest.approx(expected[1], abs=1e-6)


def test_tanh_neuron_from_the_notebook():
    x1, x2 = Value(2.0), Value(0.0)
    w1, w2 = Value(-3.0), Value(1.0)
    b = Value(6.8813735870195432)
    o = (x1 * w1 + x2 * w2 + b).tanh()
    o.backward()
    assert o.data == pytest.approx(0.7071067811865476, abs=1e-12)
    assert (x1.grad, w1.grad, x2.grad, w2.grad) == pytest.approx((-1.5, 1.0, 0.5, 0.0), abs=1e-9)


def test_tanh_decomposed_gives_same_gradients():
    def build(decomposed):
        x1, x2, w1, w2 = Value(2.0), Value(0.0), Value(-3.0), Value(1.0)
        b = Value(6.8813735870195432)
        n = x1 * w1 + x2 * w2 + b
        if decomposed:
            e = (2 * n).exp()
            o = (e - 1) / (e + 1)
        else:
            o = n.tanh()
        o.backward()
        return o.data, [x1.grad, w1.grad, x2.grad, w2.grad]

    (o1, g1), (o2, g2) = build(False), build(True)
    assert o1 == pytest.approx(o2, abs=1e-12)
    assert g1 == pytest.approx(g2, abs=1e-9)


def test_node_reuse_accumulates():
    a = Value(3.0)
    b = a + a  # db/da = 2
    b.backward()
    assert a.grad == 2.0

    a = Value(3.0)
    c = a * a  # dc/da = 2a
    c.backward()
    assert a.grad == 6.0


def test_diamond_graph():
    a_val, b_val = -2.0, 3.0
    a = Value(a_val)
    b = Value(b_val)
    d = a * b
    e = a + b
    f = d * e  # f = ab(a+b) = a^2 b + a b^2
    f.backward()
    assert a.grad == pytest.approx(2 * a_val * b_val + b_val**2)
    assert b.grad == pytest.approx(a_val**2 + 2 * a_val * b_val)


def test_grad_starts_as_float_zero():
    v = Value(1)
    assert v.grad == 0.0 and isinstance(v.grad, float)


def test_children_keep_operand_order():
    a, b = Value(1.0), Value(2.0)
    assert (a * b)._children == (a, b)
    assert (b * a)._children == (b, a)


def test_deep_chain_does_not_hit_recursion_limit():
    x = Value(1.0)
    y = x
    for _ in range(5000):
        y = y + 1
    y.backward()
    assert y.data == 5001.0
    assert x.grad == 1.0


def test_topological_order_puts_inputs_first():
    a, b = Value(1.0), Value(2.0)
    c = a * b
    d = c + a
    order = d.topological_order()
    assert order[-1] is d
    assert order.index(a) < order.index(c) < order.index(d)
    assert len(order) == 4


def test_large_inputs_do_not_overflow():
    assert Value(1000.0).tanh().data == 1.0
    assert Value(-1000.0).sigmoid().data == 0.0
    assert Value(1000.0).sigmoid().data == 1.0
    assert math.isclose(Value(0.0).sigmoid().data, 0.5)
