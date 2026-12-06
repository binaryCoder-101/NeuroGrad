import pytest

from neurograd import MLP, Neuron, Value
from neurograd.data import make_moons, to_signed
from neurograd.optim import Adam
from neurograd.scalar.losses import hinge, l2_regularization, mse


def test_parameter_counts():
    assert len(MLP(2, [16, 16, 1]).parameters()) == 337
    assert len(MLP(3, [4, 2]).parameters()) == (3 * 4 + 4) + (4 * 2 + 2)
    assert len(Neuron(5).parameters()) == 6


def test_same_seed_same_weights():
    a = [p.data for p in MLP(2, [4, 1], seed=7).parameters()]
    b = [p.data for p in MLP(2, [4, 1], seed=7).parameters()]
    c = [p.data for p in MLP(2, [4, 1], seed=8).parameters()]
    assert a == b
    assert a != c


def test_output_shapes():
    assert isinstance(MLP(2, [3, 1])([1.0, 2.0]), Value)
    out = MLP(2, [3, 4])([1.0, 2.0])
    assert isinstance(out, list) and len(out) == 4


def test_unknown_activation_is_rejected():
    with pytest.raises(ValueError, match="unknown activation"):
        MLP(2, [3, 1], activation="swish")


def test_output_layer_is_linear():
    model = MLP(1, [1], activation="tanh")
    model.layers[0].neurons[0].w[0].data = 100.0  # tanh would squash this to 1
    assert model([1.0]).data == pytest.approx(100.0)


def test_zero_grad():
    model = MLP(2, [3, 1])
    model([0.5, -0.5]).backward()
    assert any(p.grad != 0 for p in model.parameters())
    model.zero_grad()
    assert all(p.grad == 0 for p in model.parameters())


def test_gradient_reaches_every_weight():
    model = MLP(2, [4, 1], activation="tanh")
    model([0.5, -0.5]).backward()
    assert all(p.grad != 0 for p in model.parameters())


def test_overfits_four_points():
    X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    y = [0.0, 1.0, 1.0, 0.0]  # XOR
    model = MLP(2, [6, 1], activation="tanh", seed=1)
    opt = Adam(model.parameters(), lr=0.05)
    for _ in range(200):
        loss = mse([model(x) for x in X], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.data < 1e-3


def test_moons_reaches_95_percent():
    X, y = make_moons(60, noise=0.1, seed=0)
    signed = to_signed(y)
    model = MLP(2, [8, 8, 1], activation="tanh", seed=0)
    opt = Adam(model.parameters(), lr=0.05)
    for _ in range(30):
        scores = [model(x) for x in X]
        loss = hinge(scores, signed) + l2_regularization(model.parameters(), 1e-4)
        opt.zero_grad()
        loss.backward()
        opt.step()
    correct = sum((model(x).data > 0) == (label > 0) for x, label in zip(X, signed))
    assert correct / len(X) >= 0.95
