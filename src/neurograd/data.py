"""Small seeded 2D datasets, in pure Python.

Every function returns ``(X, y)``: ``X`` is a list of ``[x1, x2]`` points and ``y``
a list of integer class labels starting at 0. Use ``to_signed`` for hinge loss.
"""

from __future__ import annotations

import math
import random


def to_signed(y: list[int]) -> list[float]:
    """Map labels {0, 1} to {-1.0, +1.0}."""
    return [2.0 * label - 1.0 for label in y]


def _finish(points, labels, noise, rng):
    """Add gaussian noise, then shuffle points and labels together."""
    X = [[x + rng.gauss(0, noise), y + rng.gauss(0, noise)] for x, y in points]
    order = list(range(len(X)))
    rng.shuffle(order)
    return [X[i] for i in order], [labels[i] for i in order]


def make_moons(n: int = 100, noise: float = 0.1, seed: int = 0):
    """Two interleaving half circles."""
    rng = random.Random(seed)
    n_top = n - n // 2
    n_bottom = n // 2
    points, labels = [], []
    for i in range(n_top):
        t = math.pi * i / max(n_top - 1, 1)
        points.append((math.cos(t), math.sin(t)))
        labels.append(0)
    for i in range(n_bottom):
        t = math.pi * i / max(n_bottom - 1, 1)
        points.append((1 - math.cos(t), 0.5 - math.sin(t)))
        labels.append(1)
    return _finish(points, labels, noise, rng)


def make_circles(n: int = 100, noise: float = 0.05, factor: float = 0.5, seed: int = 0):
    """A small circle inside a big one. ``factor`` is the ratio of their radii."""
    rng = random.Random(seed)
    n_outer = n - n // 2
    n_inner = n // 2
    points, labels = [], []
    for i in range(n_outer):
        t = 2 * math.pi * i / n_outer
        points.append((math.cos(t), math.sin(t)))
        labels.append(0)
    for i in range(n_inner):
        t = 2 * math.pi * i / n_inner
        points.append((factor * math.cos(t), factor * math.sin(t)))
        labels.append(1)
    return _finish(points, labels, noise, rng)


def make_spiral(n: int = 100, noise: float = 0.05, n_classes: int = 2, seed: int = 0):
    """``n_classes`` spiral arms winding out from the origin."""
    if n_classes < 2:
        raise ValueError("n_classes must be at least 2")
    rng = random.Random(seed)
    points, labels = [], []
    for c in range(n_classes):
        m = n // n_classes + (1 if c < n % n_classes else 0)
        for i in range(m):
            r = (i + 1) / m
            t = c * 2 * math.pi / n_classes + r * 4.0
            points.append((r * math.sin(t), r * math.cos(t)))
            labels.append(c)
    return _finish(points, labels, noise, rng)


def make_xor(n: int = 100, noise: float = 0.05, seed: int = 0):
    """Points in [-1, 1]^2, labelled 1 when the signs of x1 and x2 agree."""
    rng = random.Random(seed)
    points, labels = [], []
    for _ in range(n):
        x1, x2 = rng.uniform(-1, 1), rng.uniform(-1, 1)
        points.append((x1, x2))
        labels.append(1 if x1 * x2 > 0 else 0)
    return _finish(points, labels, noise, rng)
