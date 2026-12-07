"""Losses and normalizations built from ``Tensor`` operations."""

from __future__ import annotations

import numpy as np

from neurograd.tensor.tensor import Tensor, _as_tensor


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    """``log(softmax(x))``, computed stably with the log-sum-exp trick.

    Subtracting the row maximum first keeps ``exp`` from overflowing (logits of
    1000 would otherwise give ``inf``). The shift is a constant, and the result
    doesn't depend on it mathematically, so it needs no gradient of its own.
    """
    shifted = x - Tensor(x.data.max(axis=axis, keepdims=True))
    return shifted - shifted.exp().sum(axis=axis, keepdims=True).log()


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Turn scores into probabilities along ``axis`` (stable for large scores)."""
    e = (x - Tensor(x.data.max(axis=axis, keepdims=True))).exp()
    return e / e.sum(axis=axis, keepdims=True)


def cross_entropy(logits: Tensor, targets) -> Tensor:
    """Mean cross-entropy between ``(N, C)`` logits and ``N`` integer class labels.

    This is the loss language models are trained with: ``C`` is the vocabulary and
    each row scores every candidate next token.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must have shape (N, C), got {logits.shape}")
    targets = np.asarray(targets.data if isinstance(targets, Tensor) else targets)
    if targets.shape != (logits.shape[0],):
        raise ValueError(f"expected {logits.shape[0]} targets, got shape {targets.shape}")
    if not np.issubdtype(targets.dtype, np.integer):
        if not np.all(targets == np.round(targets)):
            raise ValueError("targets must be integer class indices")
        targets = targets.astype(np.int64)
    if targets.size and (targets.min() < 0 or targets.max() >= logits.shape[1]):
        raise ValueError(f"targets must be in [0, {logits.shape[1] - 1}]")
    logp = log_softmax(logits, axis=1)
    return -logp[np.arange(logits.shape[0]), targets].mean()


def binary_cross_entropy_with_logits(logits: Tensor, targets) -> Tensor:
    """Mean binary cross-entropy, taking raw scores instead of probabilities.

    Uses ``softplus(z) - z*y``, which equals ``-[y log σ(z) + (1-y) log(1-σ(z))]``
    but never takes the log of 0. Its gradient is exactly ``σ(z) - y``.
    """
    targets = _as_tensor(targets)
    _check_same_shape(logits, targets)
    return (logits.softplus() - logits * targets).mean()


def mse(pred: Tensor, target) -> Tensor:
    """Mean squared error."""
    target = _as_tensor(target)
    _check_same_shape(pred, target)
    return ((pred - target) ** 2).mean()


def hinge(scores: Tensor, labels) -> Tensor:
    """Mean SVM "max-margin" loss. Labels must be -1 or +1."""
    labels = _as_tensor(labels)
    _check_same_shape(scores, labels)
    return (1 - labels * scores).relu().mean()


def _check_same_shape(a: Tensor, b: Tensor):
    # (N, 1) predictions against (N,) targets would silently broadcast to (N, N).
    if a.shape != b.shape:
        raise ValueError(
            f"prediction shape {a.shape} doesn't match target shape {b.shape}; "
            "reshape one of them (a classic silent bug otherwise)"
        )
