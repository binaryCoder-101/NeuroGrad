"""Per-layer gradient health for tensor MLPs.

These are the numbers worth watching while a network trains, as in Karpathy's
"Building makemore Part 3" lecture:

- **gradient norm per layer.** If early layers get thousands of times less gradient
  than late ones, the early layers barely learn (vanishing gradients). If it's
  huge, steps overshoot (exploding gradients).
- **update / weight ratio.** How much one optimizer step changed the weights,
  relative to their size. Around 1e-3 is healthy; much bigger means the learning
  rate is too high.
- **dead ReLUs.** Units that output 0 for every input. They pass no gradient back,
  so they never recover.
- **saturated tanh / sigmoid.** Outputs near their flat extremes, where the local
  gradient is almost 0. Alarming at initialization, but normal once a network is
  confident, so it is reported without a warning.

Gradient and weight statistics use each layer's weight matrix (not its bias).
"""

from __future__ import annotations

import math

import numpy as np

from neurograd.tensor.nn import Linear, ReLU, Sigmoid, Tanh

VANISHING_RATIO = 1e-3  # layer grad norm below this fraction of the largest layer's
VANISHING_NORM = 1e-4  # every layer's grad norm below this, while the loss is still high
SETTLED_LOSS = 0.05  # below this loss, small gradients just mean training has converged
EXPLODING_NORM = 1e2  # a single layer's gradient norm above this
DEAD_FRACTION = 0.5  # at least this fraction of a ReLU layer's units dead
SATURATION_LEVEL = 0.97  # |tanh| above this (or sigmoid within 0.03 of 0 or 1)


def _pairs(model):
    """Each ``Linear`` layer with the activation layer right after it (or None)."""
    layers = list(model)
    out = []
    for i, layer in enumerate(layers):
        if isinstance(layer, Linear):
            nxt = layers[i + 1] if i + 1 < len(layers) else None
            out.append((layer, nxt if isinstance(nxt, (Tanh, ReLU, Sigmoid)) else None))
    return out


def snapshot(model) -> list[np.ndarray]:
    """Copies of every ``Linear`` weight, to compare against after an optimizer step."""
    return [linear.weight.data.copy() for linear, _ in _pairs(model)]


def _finite(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


def layer_stats(model, before: list[np.ndarray] | None = None) -> list[dict]:
    """Statistics for every ``Linear`` layer of ``model``, input side first.

    Args:
        model: a :class:`~neurograd.tensor.nn.Sequential` (e.g. an ``MLP``) after a
            forward and backward pass.
        before: the :func:`snapshot` taken before the last optimizer step, for the
            update/weight ratio. Without it, ``update_ratio`` is None.

    Non-finite numbers come back as None, with ``finite`` set to False.
    """
    stats = []
    for i, (linear, act) in enumerate(_pairs(model)):
        w = linear.weight.data
        g = linear.weight.grad if linear.weight.grad is not None else np.zeros_like(w)
        weight_norm = float(np.linalg.norm(w))
        grad_norm = float(np.linalg.norm(g))
        update_ratio = None
        if before is not None and i < len(before):
            update_ratio = float(np.linalg.norm(w - before[i])) / max(weight_norm, 1e-12)

        dead = saturated = None
        out = act.last_output if act is not None else None
        if out is not None and out.size:
            if isinstance(act, ReLU):
                dead = float(np.mean(np.all(out <= 0, axis=0)))
            elif isinstance(act, Tanh):
                saturated = float(np.mean(np.abs(out) > SATURATION_LEVEL))
            else:
                saturated = float(np.mean(np.abs(out - 0.5) > SATURATION_LEVEL - 0.5))

        finite = all(math.isfinite(v) for v in (grad_norm, weight_norm, float(np.sum(g))))
        stats.append(
            {
                "layer": i + 1,
                "shape": [linear.nin, linear.nout],
                "activation": act.name if act is not None else None,
                "grad_norm": _finite(grad_norm),
                "grad_mean_abs": _finite(float(np.mean(np.abs(g)))),
                "weight_norm": _finite(weight_norm),
                "update_ratio": None if update_ratio is None else _finite(update_ratio),
                "dead_fraction": dead,
                "saturated_fraction": saturated,
                "finite": finite,
            }
        )
    return stats


def warnings(stats: list[dict], loss: float | None = None) -> list[dict]:
    """Problems found in :func:`layer_stats` output, most serious kind first.

    Each is ``{kind, layer, message, suggested_fix}``, ``kind`` being one of
    ``nan``, ``exploding``, ``vanishing`` or ``dead_relu``. (Saturation is in the stats
    but not warned about: trained tanh networks saturate on their own.)

    Pass the current ``loss`` if you have it: tiny gradients everywhere are only a
    problem while the loss is still high (after convergence they're expected).
    """
    found = []

    broken = [s for s in stats if not s["finite"]]
    if broken:
        found.append(
            {
                "kind": "nan",
                "layer": broken[0]["layer"],
                "message": "Gradients or weights became NaN or infinite. Training has diverged.",
                "suggested_fix": "Reset, then lower the learning rate or turn on clipping.",
            }
        )
        return found  # every other number is meaningless now

    norms = [s["grad_norm"] for s in stats]
    worst = max(stats, key=lambda s: s["grad_norm"])
    if worst["grad_norm"] > EXPLODING_NORM:
        found.append(
            {
                "kind": "exploding",
                "layer": worst["layer"],
                "message": (
                    f"Layer {worst['layer']} has a gradient norm of {worst['grad_norm']:.3g}. "
                    "Steps this large overshoot and can blow training up."
                ),
                "suggested_fix": (
                    "Use xavier or he initialization, lower the learning rate, "
                    "or turn on gradient clipping."
                ),
            }
        )

    top = max(norms)
    weakest = min(stats, key=lambda s: s["grad_norm"])
    still_learning = loss is None or loss > SETTLED_LOSS
    if 0 < top < VANISHING_NORM and still_learning:
        found.append(
            {
                "kind": "vanishing",
                "layer": weakest["layer"],
                "message": (
                    f"Every layer's gradient is tiny (at most {top:.2g}), so the weights "
                    "barely move. The signal shrinks as it passes through the layers."
                ),
                "suggested_fix": "Use xavier initialization for tanh or sigmoid, he for ReLU.",
            }
        )
    elif len(stats) > 1 and top > 0 and weakest["grad_norm"] / top < VANISHING_RATIO:
        strongest = stats[norms.index(top)]["layer"]
        amount = (
            f"{top / weakest['grad_norm']:.3g}× less gradient"
            if weakest["grad_norm"] > 0
            else "no gradient at all, unlike"
        )
        found.append(
            {
                "kind": "vanishing",
                "layer": weakest["layer"],
                "message": (
                    f"Layer {weakest['layer']} gets {amount} than layer {strongest}, "
                    "so it barely learns."
                ),
                "suggested_fix": (
                    "Use xavier initialization for tanh or sigmoid, he for ReLU, or fewer layers."
                ),
            }
        )

    for s in stats:
        if s["dead_fraction"] is not None and s["dead_fraction"] >= DEAD_FRACTION:
            found.append(
                {
                    "kind": "dead_relu",
                    "layer": s["layer"],
                    "message": (
                        f"{s['dead_fraction']:.0%} of layer {s['layer']}'s ReLU units output 0 "
                        "for every input. They pass back no gradient, so they never recover."
                    ),
                    "suggested_fix": (
                        "Lower the learning rate, use he initialization, or switch to tanh."
                    ),
                }
            )
    return found
