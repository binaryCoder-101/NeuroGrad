"""Broadcasting: every binary op, every shape pair from the plan, both operand orders."""

import numpy as np
import pytest

from conftest import check_against_torch
from neurograd.tensor import unbroadcast

rng = np.random.default_rng(7)

SHAPE_PAIRS = [((3, 1), (1, 4)), ((5,), (2, 5)), ((2, 3), ()), ((4, 1, 3), (2, 3)), ((1,), (3, 2))]
OPS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
}
CASES = [(op, sa, sb) for op in OPS for pair in SHAPE_PAIRS for sa, sb in (pair, pair[::-1])]


def operand(shape, op, is_divisor):
    if op == "div" and is_divisor:
        return rng.uniform(0.5, 2.0, shape)
    return rng.standard_normal(shape)


@pytest.mark.parametrize("op,sa,sb", CASES, ids=[f"{o}-{a}-{b}" for o, a, b in CASES])
def test_binary_op_broadcasting(op, sa, sb):
    fn = OPS[op]
    check_against_torch(fn, fn, operand(sa, op, False), operand(sb, op, True))


@pytest.mark.parametrize(
    "grad_shape,shape,expected",
    [
        ((2, 3), (2, 3), (2, 3)),
        ((2, 3), (3,), (3,)),
        ((2, 3), (1, 3), (1, 3)),
        ((2, 3), (2, 1), (2, 1)),
        ((2, 3), (), ()),
        ((4, 2, 3), (2, 1), (2, 1)),
    ],
)
def test_unbroadcast_shapes(grad_shape, shape, expected):
    grad = np.ones(grad_shape)
    out = unbroadcast(grad, shape)
    assert out.shape == expected
    assert out.sum() == grad.sum()  # summing never loses gradient
