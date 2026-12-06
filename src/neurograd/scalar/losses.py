"""Loss functions over sequences of ``Value`` predictions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from neurograd.scalar.engine import Value


def mse(preds: Sequence[Value], targets: Sequence[float]) -> Value:
    """Mean squared error."""
    total = sum(((p - t) ** 2 for p, t in zip(preds, targets)), Value(0.0))
    return total * (1.0 / len(preds))


def hinge(scores: Sequence[Value], labels: Sequence[float]) -> Value:
    """Mean SVM "max-margin" loss. Labels must be -1 or +1."""
    total = sum(((1 + (-y) * s).relu() for s, y in zip(scores, labels)), Value(0.0))
    return total * (1.0 / len(scores))


def binary_cross_entropy(
    probs: Sequence[Value], targets: Sequence[float], eps: float = 1e-12
) -> Value:
    """Mean binary cross-entropy. ``probs`` are probabilities in (0, 1), e.g. ``score.sigmoid()``.

    ``eps`` keeps ``log`` away from zero. It is the 2-class case of the
    cross-entropy loss language models are trained with.
    """
    total = Value(0.0)
    for p, y in zip(probs, targets):
        total = total + (-1.0) * (y * (p + eps).log() + (1 - y) * (1 - p + eps).log())
    return total * (1.0 / len(probs))


def l2_regularization(params: Iterable[Value], alpha: float = 1e-4) -> Value:
    """``alpha * sum(p^2)``: discourages large weights. Add it to a data loss."""
    return sum((p * p for p in params), Value(0.0)) * alpha
