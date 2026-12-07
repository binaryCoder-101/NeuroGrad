"""Tensor layers: shapes and parameter counts match torch.nn, and the spiral gets learned."""

import numpy as np
import pytest

from conftest import torch
from neurograd.data import make_spiral
from neurograd.optim import Adam
from neurograd.tensor import Tensor
from neurograd.tensor import functional as F
from neurograd.tensor.nn import MLP, Linear, ReLU, Sequential, Sigmoid, Tanh

SHAPES = [(2, [1]), (2, [16, 16, 3]), (3, [8, 8, 8, 1]), (2, [64, 2]), (5, [4, 7, 3])]


def torch_mlp(nin, nouts, act=torch.nn.Tanh):
    sizes = [nin, *nouts]
    layers = []
    for i in range(len(nouts)):
        layers.append(torch.nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(nouts) - 1:
            layers.append(act())
    return torch.nn.Sequential(*layers)


@pytest.mark.parametrize("nin,nouts", SHAPES)
def test_parameter_count_matches_torch(nin, nouts):
    ours = sum(p.size for p in MLP(nin, nouts).parameters())
    theirs = sum(p.numel() for p in torch_mlp(nin, nouts).parameters())
    assert ours == theirs


@pytest.mark.parametrize(
    "activation,torch_act",
    [("tanh", torch.nn.Tanh), ("relu", torch.nn.ReLU), ("sigmoid", torch.nn.Sigmoid)],
)
def test_forward_and_backward_match_torch(activation, torch_act):
    """Same weights in both libraries give the same outputs and the same gradients."""
    model = MLP(3, [5, 4, 2], activation=activation, seed=1)
    ref = torch_mlp(3, [5, 4, 2], torch_act).double()
    ours_linear = [layer for layer in model if isinstance(layer, Linear)]
    theirs_linear = [layer for layer in ref if isinstance(layer, torch.nn.Linear)]
    with torch.no_grad():
        for a, b in zip(ours_linear, theirs_linear):
            b.weight.copy_(torch.tensor(a.weight.data.T))  # torch stores (out, in)
            b.bias.copy_(torch.tensor(a.bias.data))

    X = np.random.default_rng(0).standard_normal((6, 3))
    y = np.array([0, 1, 1, 0, 1, 0])
    loss = F.cross_entropy(model(X), y)
    loss.backward()
    tloss = torch.nn.functional.cross_entropy(ref(torch.tensor(X)), torch.tensor(y))
    tloss.backward()

    assert loss.item() == pytest.approx(tloss.item(), abs=1e-12)
    for a, b in zip(ours_linear, theirs_linear):
        np.testing.assert_allclose(a.weight.grad, b.weight.grad.numpy().T, atol=1e-12)
        np.testing.assert_allclose(a.bias.grad, b.bias.grad.numpy(), atol=1e-12)


def test_mlp_structure():
    model = MLP(2, [16, 16, 3], activation="relu")
    kinds = [type(layer) for layer in model]
    assert kinds == [Linear, ReLU, Linear, ReLU, Linear]
    assert model(np.zeros((7, 2))).shape == (7, 3)
    assert isinstance(Sequential(Linear(2, 3), Sigmoid()), Sequential)


@pytest.mark.parametrize(
    "init,std",
    [
        ("xavier", np.sqrt(2 / 800)),
        ("he", np.sqrt(2 / 400)),
        ("too_small", 0.01),
        ("too_large", 3.0),
    ],
)
def test_init_scales(init, std):
    layer = Linear(400, 400, init=init, rng=np.random.default_rng(0))
    assert layer.weight.data.std() == pytest.approx(std, rel=0.02)
    assert np.all(layer.bias.data == 0)


def test_default_init_is_uniform_like_torch():
    layer = Linear(100, 50, rng=np.random.default_rng(0))
    bound = 1 / np.sqrt(100)
    for p in layer.parameters():
        assert np.abs(p.data).max() <= bound
        assert np.abs(p.data).max() > 0.9 * bound


def test_seed_controls_weights():
    a, b, c = MLP(2, [8, 1], seed=3), MLP(2, [8, 1], seed=3), MLP(2, [8, 1], seed=4)
    np.testing.assert_array_equal(a[0].weight.data, b[0].weight.data)
    assert not np.array_equal(a[0].weight.data, c[0].weight.data)


def test_bad_options_raise():
    with pytest.raises(ValueError, match="init"):
        Linear(2, 2, init="zeros")
    with pytest.raises(ValueError, match="activation"):
        MLP(2, [4, 1], activation="gelu")
    with pytest.raises(ValueError):
        MLP(2, [])


def test_activations_remember_last_output():
    act = Tanh()
    assert act.last_output is None
    out = act(Tensor([[-1.0, 0.0, 2.0]]))
    np.testing.assert_array_equal(act.last_output, out.data)


def test_zero_grad():
    model = MLP(2, [4, 1])
    model(np.ones((3, 2))).sum().backward()
    assert any(np.any(p.grad != 0) for p in model.parameters())
    model.zero_grad()
    assert all(np.all(p.grad == 0) for p in model.parameters())


def test_three_class_spiral_reaches_95_percent():
    """Softmax cross-entropy over 3 classes: the LLM pre-training loss, with a 3-word vocabulary."""
    X, y = make_spiral(300, noise=0.05, n_classes=3, seed=0)
    X, y = np.array(X), np.array(y)
    model = MLP(2, [16, 16, 3], activation="tanh", seed=0)
    opt = Adam(model.parameters(), lr=0.02)
    for _ in range(600):
        loss = F.cross_entropy(model(X), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    accuracy = np.mean(model(X).data.argmax(axis=1) == y)
    assert accuracy >= 0.95
