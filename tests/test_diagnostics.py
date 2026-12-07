"""Gradient diagnostics: correct numbers, and warnings that fire on broken setups only."""

import numpy as np
import pytest

from neurograd.data import make_spiral
from neurograd.diagnostics import layer_stats, snapshot, warnings
from neurograd.optim import SGD
from neurograd.tensor import functional as F
from neurograd.tensor.nn import MLP

X, Y = (np.array(a) for a in make_spiral(300, noise=0.05, n_classes=3, seed=0))


def forward_backward(model):
    model.zero_grad()
    loss = F.cross_entropy(model(X), Y)
    loss.backward()
    return loss.item()


def kinds(model):
    loss = forward_backward(model)
    return [w["kind"] for w in warnings(layer_stats(model), loss)]


def test_stats_numbers():
    model = MLP(2, [8, 8, 3], activation="relu", init="he")
    forward_backward(model)
    before = snapshot(model)
    SGD(model.parameters(), lr=0.1).step()
    stats = layer_stats(model, before)

    assert [s["layer"] for s in stats] == [1, 2, 3]
    assert [s["shape"] for s in stats] == [[2, 8], [8, 8], [8, 3]]
    assert [s["activation"] for s in stats] == ["relu", "relu", None]
    first = model[0].weight
    assert stats[0]["grad_norm"] == pytest.approx(np.linalg.norm(first.grad))
    assert stats[0]["grad_mean_abs"] == pytest.approx(np.abs(first.grad).mean())
    assert stats[0]["weight_norm"] == pytest.approx(np.linalg.norm(first.data))
    # One SGD step moves the weights by lr * grad.
    expected = 0.1 * np.linalg.norm(first.grad) / np.linalg.norm(first.data)
    assert stats[0]["update_ratio"] == pytest.approx(expected)
    assert stats[2]["dead_fraction"] is None and stats[2]["saturated_fraction"] is None


def test_no_update_ratio_without_snapshot():
    model = MLP(2, [4, 3])
    forward_backward(model)
    assert all(s["update_ratio"] is None for s in layer_stats(model))


@pytest.mark.parametrize(
    "activation,init",
    [("tanh", "default"), ("tanh", "xavier"), ("relu", "he"), ("relu", "default")],
)
def test_healthy_setups_have_no_warnings(activation, init):
    assert kinds(MLP(2, [16, 16, 3], activation=activation, init=init)) == []


def test_dead_relus():
    model = MLP(2, [16, 16, 3], activation="relu", init="he")
    model[2].bias.data[:12] = -100.0  # 12 of 16 units in layer 2 can never turn on
    loss = forward_backward(model)
    stats = layer_stats(model)
    assert stats[1]["dead_fraction"] == 0.75
    found = warnings(stats, loss)
    assert [(w["kind"], w["layer"]) for w in found] == [("dead_relu", 2)]
    assert "75%" in found[0]["message"]


def test_vanishing_through_deep_sigmoid():
    """Sigmoid's slope is at most 0.25, so each layer shrinks the gradient."""
    assert "vanishing" in kinds(MLP(2, [16, 16, 16, 16, 3], activation="sigmoid"))


def test_vanishing_with_too_small_init():
    assert "vanishing" in kinds(MLP(2, [16, 16, 16, 3], init="too_small"))


def test_small_gradients_after_convergence_are_fine():
    model = MLP(2, [16, 16, 16, 3], init="too_small")
    forward_backward(model)
    assert warnings(layer_stats(model), loss=0.01) == []


def test_exploding_with_too_large_init():
    found = kinds(MLP(2, [16, 16, 16, 3], activation="relu", init="too_large"))
    assert "exploding" in found


def test_nan_replaces_every_other_warning():
    model = MLP(2, [16, 16, 3], activation="relu", init="too_large")
    model[0].weight.data[0, 0] = np.nan
    forward_backward(model)
    stats = layer_stats(model)
    assert stats[0]["grad_norm"] is None and not stats[0]["finite"]
    assert [w["kind"] for w in warnings(stats)] == ["nan"]
