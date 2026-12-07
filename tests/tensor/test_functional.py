import numpy as np
import pytest
import torch.nn.functional as tF

from conftest import TOL, check_against_torch, torch
from neurograd.tensor import Tensor
from neurograd.tensor import functional as F

rng = np.random.default_rng(3)
LOGITS = rng.standard_normal((6, 4))
TARGETS = np.array([0, 3, 1, 1, 2, 0])


@pytest.mark.parametrize("axis", [-1, 0])
def test_log_softmax(axis):
    check_against_torch(
        lambda x: F.log_softmax(x, axis), lambda x: tF.log_softmax(x, dim=axis), LOGITS
    )


@pytest.mark.parametrize("axis", [-1, 0])
def test_softmax(axis):
    check_against_torch(lambda x: F.softmax(x, axis), lambda x: tF.softmax(x, dim=axis), LOGITS)


def test_softmax_rows_sum_to_one():
    assert np.allclose(F.softmax(Tensor(LOGITS)).data.sum(axis=1), 1.0)


@pytest.mark.parametrize("scale", [1.0, 1000.0], ids=["normal", "huge-logits"])
def test_cross_entropy_matches_pytorch(scale):
    logits = LOGITS * scale
    ours = Tensor(logits, requires_grad=True)
    loss = F.cross_entropy(ours, TARGETS)
    loss.backward()

    theirs = torch.tensor(logits, requires_grad=True)
    tloss = tF.cross_entropy(theirs, torch.tensor(TARGETS))
    tloss.backward()

    assert np.isfinite(loss.item()) and np.all(np.isfinite(ours.grad))
    assert loss.item() == pytest.approx(tloss.item(), abs=TOL * scale)
    np.testing.assert_allclose(ours.grad, theirs.grad.numpy(), atol=TOL)


def test_cross_entropy_gradient_is_probability_minus_target():
    ours = Tensor(LOGITS, requires_grad=True)
    F.cross_entropy(ours, TARGETS).backward()
    probs = F.softmax(Tensor(LOGITS)).data
    probs[np.arange(len(TARGETS)), TARGETS] -= 1
    np.testing.assert_allclose(ours.grad, probs / len(TARGETS), atol=1e-12)


def test_cross_entropy_accepts_integer_valued_floats():
    assert F.cross_entropy(Tensor(LOGITS), TARGETS.astype(float)).item() > 0


@pytest.mark.parametrize(
    "targets,fragment",
    [
        ([0, 1], "expected 6 targets"),
        ([0.5] * 6, "integer class"),
        ([0, 1, 2, 3, 4, 0], r"\[0, 3\]"),
    ],
)
def test_cross_entropy_validates_targets(targets, fragment):
    with pytest.raises(ValueError, match=fragment):
        F.cross_entropy(Tensor(LOGITS), targets)


def test_cross_entropy_needs_2d_logits():
    with pytest.raises(ValueError, match=r"\(N, C\)"):
        F.cross_entropy(Tensor(LOGITS[0]), [0])


def test_bce_with_logits_matches_pytorch():
    z = np.array([-800.0, -20, -1.5, 0.0, 0.3, 4, 30, 800])
    y = np.array([0.0, 1, 0, 1, 0, 1, 0, 1])
    check_against_torch(
        lambda t: F.binary_cross_entropy_with_logits(t, y),
        lambda t: tF.binary_cross_entropy_with_logits(t, torch.tensor(y)),
        z,
    )


def test_bce_gradient_at_zero_logit():
    """A common shortcut formula gets this wrong: the gradient at z = 0 must be 0.5 - y."""
    z = Tensor([0.0], requires_grad=True)
    F.binary_cross_entropy_with_logits(z, [1.0]).backward()
    assert z.grad[0] == pytest.approx(-0.5)


def test_mse_matches_pytorch():
    target = rng.standard_normal((5, 2))
    check_against_torch(
        lambda p: F.mse(p, target),
        lambda p: tF.mse_loss(p, torch.tensor(target)),
        rng.standard_normal((5, 2)),
    )


def test_hinge_matches_pytorch():
    labels = np.array([1.0, -1, 1, -1, 1])
    scores = np.array([0.3, -2.0, 1.7, 0.4, -0.6])
    check_against_torch(
        lambda s: F.hinge(s, labels),
        lambda s: torch.relu(1 - torch.tensor(labels) * s).mean(),
        scores,
    )


@pytest.mark.parametrize("loss", [F.mse, F.hinge, F.binary_cross_entropy_with_logits])
def test_losses_reject_mismatched_shapes(loss):
    with pytest.raises(ValueError, match="doesn't match"):
        loss(Tensor(np.zeros((4, 1))), np.zeros(4))
