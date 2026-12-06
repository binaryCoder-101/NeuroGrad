import pytest

from conftest import TOL, t64, torch
from neurograd import Value
from neurograd.scalar.losses import binary_cross_entropy, hinge, l2_regularization, mse


def test_binary_cross_entropy_matches_pytorch():
    logits = [-2.0, -0.3, 0.4, 1.7, 3.1]
    targets = [0.0, 1.0, 0.0, 1.0, 1.0]

    values = [Value(z) for z in logits]
    loss = binary_cross_entropy([v.sigmoid() for v in values], targets)
    loss.backward()

    tl = [t64(z) for z in logits]
    probs = torch.stack([torch.sigmoid(z) for z in tl])
    tloss = torch.nn.functional.binary_cross_entropy(
        probs, torch.tensor(targets, dtype=torch.float64)
    )
    tloss.backward()

    assert loss.data == pytest.approx(tloss.item(), abs=TOL)
    for v, t in zip(values, tl):
        assert v.grad == pytest.approx(t.grad.item(), abs=TOL)


def test_bce_handles_saturated_probabilities():
    loss = binary_cross_entropy([Value(0.0), Value(1.0)], [1.0, 0.0])
    assert loss.data > 0 and loss.data < 40  # large but finite
    loss.backward()


def test_mse_matches_pytorch():
    preds = [0.2, -1.0, 3.0]
    targets = [0.0, 1.0, 2.5]
    values = [Value(p) for p in preds]
    loss = mse(values, targets)
    loss.backward()

    tp = [t64(p) for p in preds]
    tloss = torch.nn.functional.mse_loss(
        torch.stack(tp), torch.tensor(targets, dtype=torch.float64)
    )
    tloss.backward()

    assert loss.data == pytest.approx(tloss.item(), abs=TOL)
    for v, t in zip(values, tp):
        assert v.grad == pytest.approx(t.grad.item(), abs=TOL)


def test_hinge_matches_pytorch():
    scores = [0.3, -0.8, 2.0, 0.9]
    labels = [1.0, 1.0, 1.0, -1.0]
    values = [Value(s) for s in scores]
    loss = hinge(values, labels)
    loss.backward()

    ts = [t64(s) for s in scores]
    tloss = torch.relu(
        1 - torch.tensor(labels, dtype=torch.float64) * torch.stack(ts)
    ).mean()
    tloss.backward()

    assert loss.data == pytest.approx(tloss.item(), abs=TOL)
    for v, t in zip(values, ts):
        assert v.grad == pytest.approx(t.grad.item(), abs=TOL)


def test_l2_regularization():
    params = [Value(1.0), Value(-2.0)]
    reg = l2_regularization(params, alpha=0.1)
    reg.backward()
    assert reg.data == pytest.approx(0.5)
    assert [p.grad for p in params] == pytest.approx([0.2, -0.4])
