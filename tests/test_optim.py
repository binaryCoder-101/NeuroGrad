"""Optimizers match torch.optim, for both float parameters (Value) and array parameters."""

import numpy as np
import pytest

from conftest import TOL, torch
from neurograd import Value
from neurograd.optim import SGD, Adam, clip_grad_norm

START = [0.7, -1.3, 0.4, 2.0]


def loss_fn(w):
    """Any smooth function of four parameters, written with operators both libraries share."""
    return (w[0] * w[1] + w[2]) ** 2 + w[3] * w[0] + (w[1] - w[3]) ** 2 + w[2] ** 4


def torch_loss(w):
    return (w[0] * w[1] + w[2]) ** 2 + w[3] * w[0] + (w[1] - w[3]) ** 2 + w[2] ** 4


CONFIGS = [
    ("sgd", SGD, dict(lr=0.02), torch.optim.SGD, dict(lr=0.02)),
    (
        "sgd_momentum",
        SGD,
        dict(lr=0.02, momentum=0.9),
        torch.optim.SGD,
        dict(lr=0.02, momentum=0.9),
    ),
    (
        "sgd_wd",
        SGD,
        dict(lr=0.02, momentum=0.8, weight_decay=0.05),
        torch.optim.SGD,
        dict(lr=0.02, momentum=0.8, weight_decay=0.05),
    ),
    ("adam", Adam, dict(lr=0.05), torch.optim.Adam, dict(lr=0.05)),
    (
        "adam_betas",
        Adam,
        dict(lr=0.01, betas=(0.8, 0.9), eps=1e-6),
        torch.optim.Adam,
        dict(lr=0.01, betas=(0.8, 0.9), eps=1e-6),
    ),
    (
        "adamw",
        Adam,
        dict(lr=0.05, weight_decay=0.1),
        torch.optim.AdamW,
        dict(lr=0.05, weight_decay=0.1),
    ),
]
IDS = [c[0] for c in CONFIGS]


def run_torch(opt_cls, kwargs, steps=10):
    w = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in START]
    opt = opt_cls(w, **kwargs)
    for _ in range(steps):
        opt.zero_grad()
        torch_loss(w).backward()
        opt.step()
    return [p.item() for p in w]


@pytest.mark.parametrize("name,cls,kwargs,tcls,tkwargs", CONFIGS, ids=IDS)
def test_matches_torch_on_values(name, cls, kwargs, tcls, tkwargs):
    w = [Value(x) for x in START]
    opt = cls(w, **kwargs)
    for _ in range(10):
        opt.zero_grad()
        loss_fn(w).backward()
        opt.step()
    assert [p.data for p in w] == pytest.approx(run_torch(tcls, tkwargs), abs=TOL)


class ArrayParam:
    """Stand-in for a tensor parameter: .data and .grad are NumPy arrays."""

    def __init__(self, data):
        self.data = np.array(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)


@pytest.mark.parametrize("name,cls,kwargs,tcls,tkwargs", CONFIGS, ids=IDS)
def test_matches_torch_on_arrays(name, cls, kwargs, tcls, tkwargs):
    start = np.array([[0.7, -1.3], [0.4, 2.0]])
    p = ArrayParam(start)
    opt = cls([p], **kwargs)

    tw = torch.tensor(start, dtype=torch.float64, requires_grad=True)
    topt = tcls([tw], **tkwargs)

    for _ in range(10):
        # d/dw of sum(w^3 + w * [1, 2]) = 3 w^2 + [1, 2]
        opt.zero_grad()
        p.grad = 3 * p.data**2 + np.array([1.0, 2.0])
        opt.step()

        topt.zero_grad()
        (tw**3 + tw * torch.tensor([1.0, 2.0], dtype=torch.float64)).sum().backward()
        topt.step()

    assert np.allclose(p.data, tw.detach().numpy(), atol=TOL, rtol=0)


def test_zero_grad_sets_plain_zero():
    w = [Value(-3.0), Value(2.0)]
    for p in w:
        p.grad = 5.0
    SGD(w).zero_grad()
    assert [p.grad for p in w] == [0.0, 0.0]
    assert str(w[0].grad) == "0.0"  # not "-0.0"


def test_adam_converges_on_a_quadratic():
    w = [Value(5.0)]
    opt = Adam(w, lr=0.3)
    for _ in range(200):
        opt.zero_grad()
        ((w[0] - 2) ** 2).backward()
        opt.step()
    assert w[0].data == pytest.approx(2.0, abs=1e-2)


@pytest.mark.parametrize("max_norm", [0.5, 100.0], ids=["clipped", "untouched"])
def test_clip_grad_norm_matches_torch(max_norm):
    grads = [3.0, -4.0, 1.5]
    w = [Value(0.0) for _ in grads]
    for p, g in zip(w, grads):
        p.grad = g
    norm = clip_grad_norm(w, max_norm)

    tw = [torch.tensor(0.0, dtype=torch.float64, requires_grad=True) for _ in grads]
    for p, g in zip(tw, grads):
        p.grad = torch.tensor(g, dtype=torch.float64)
    tnorm = torch.nn.utils.clip_grad_norm_(tw, max_norm)

    assert norm == pytest.approx(tnorm.item(), abs=TOL)
    assert [p.grad for p in w] == pytest.approx([p.grad.item() for p in tw], abs=TOL)


def test_clip_grad_norm_on_arrays():
    p = ArrayParam([[3.0, 0.0], [0.0, 4.0]])
    p.grad = np.array([[3.0, 0.0], [0.0, 4.0]])
    norm = clip_grad_norm([p], 1.0)
    assert norm == pytest.approx(5.0)
    assert np.linalg.norm(p.grad) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("name,cls,kwargs,tcls,tkwargs", CONFIGS, ids=IDS)
def test_matches_torch_on_tensor_parameters(name, cls, kwargs, tcls, tkwargs):
    """A tiny two-layer network built from Tensors, trained 10 steps, against torch."""
    from neurograd.tensor import Tensor

    rng = np.random.default_rng(5)
    x = rng.standard_normal((4, 3))
    w1_0, w2_0 = rng.standard_normal((3, 5)), rng.standard_normal((5, 2))

    w1, w2 = Tensor(w1_0, requires_grad=True), Tensor(w2_0, requires_grad=True)
    opt = cls([w1, w2], **kwargs)
    tw1 = torch.tensor(w1_0, requires_grad=True)
    tw2 = torch.tensor(w2_0, requires_grad=True)
    topt = tcls([tw1, tw2], **tkwargs)
    tx = torch.tensor(x)

    for _ in range(10):
        opt.zero_grad()
        (((Tensor(x) @ w1).tanh() @ w2) ** 2).mean().backward()
        opt.step()

        topt.zero_grad()
        ((torch.tanh(tx @ tw1) @ tw2) ** 2).mean().backward()
        topt.step()

    np.testing.assert_allclose(w1.data, tw1.detach().numpy(), atol=TOL, rtol=0)
    np.testing.assert_allclose(w2.data, tw2.detach().numpy(), atol=TOL, rtol=0)


def test_clip_grad_norm_on_tensor_parameters():
    from neurograd.tensor import Tensor

    rng = np.random.default_rng(6)
    grads = [rng.standard_normal((3, 2)) * 5, rng.standard_normal(4) * 5]
    ours = [Tensor(np.zeros_like(g), requires_grad=True) for g in grads]
    for p, g in zip(ours, grads):
        p.grad = g.copy()
    norm = clip_grad_norm(ours, 1.0)

    theirs = [torch.zeros(g.shape, dtype=torch.float64, requires_grad=True) for g in grads]
    for p, g in zip(theirs, grads):
        p.grad = torch.tensor(g)
    tnorm = torch.nn.utils.clip_grad_norm_(theirs, 1.0)

    assert norm == pytest.approx(tnorm.item(), abs=TOL)
    for p, t in zip(ours, theirs):
        np.testing.assert_allclose(p.grad, t.grad.numpy(), atol=TOL)
