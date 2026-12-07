"""The web app's only entry point into NeuroGrad.

The browser calls :func:`dispatch` with a function name and JSON arguments and
gets a JSON string back, always shaped ``{"ok": true, "result": ...}`` or
``{"ok": false, "error": {...}}``. Keeping the boundary to strings in and out
means everything here can be tested with plain pytest, no browser needed.

Expression mode uses only the scalar engine. Training and the optimizer race use
the tensor engine, which needs NumPy, so :mod:`neurograd.training` is imported
inside those functions: importing this module never loads NumPy.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from neurograd import __version__
from neurograd.errors import ConfigError
from neurograd.expr import ExpressionError, parse_expression
from neurograd.viz import assign_ids, backward_trace, graph_to_dict


def version() -> dict:
    return {"version": __version__}


def expression_build(src: str, values: Mapping[str, float] | None = None) -> dict:
    """Parse ``src``, and return its graph (forward values, zero grads) and backward frames."""
    parsed = parse_expression(src, values)
    root = parsed.output
    graph = graph_to_dict(root, inputs=parsed.inputs.values())
    try:
        frames = backward_trace(root)
    except (ZeroDivisionError, OverflowError, ValueError):
        raise ExpressionError(
            "The forward pass works, but a derivative is undefined at these inputs "
            "(for example sqrt at 0). Try other values."
        ) from None
    ids = assign_ids(root)
    return {
        "graph": graph,
        "frames": frames,
        "inputs": [
            {"name": name, "id": ids[id(node)], "value": node.data, "grad": node.grad}
            for name, node in parsed.inputs.items()
        ],
    }


# ---- training mode ------------------------------------------------------------------

_session: dict = {"training": None, "race": None}

MAX_STEPS_PER_CALL = 1000


def _steps(n_steps) -> int:
    n = int(n_steps)
    if not 1 <= n <= MAX_STEPS_PER_CALL:
        raise ConfigError(f"n_steps must be between 1 and {MAX_STEPS_PER_CALL}")
    return n


def _require(name: str):
    run = _session[name]
    if run is None:
        raise ConfigError(f"no {name} session yet; call {name}_create first")
    return run


def training_create(config: dict | None = None) -> dict:
    """Start a new training session, replacing any previous one.

    Returns the parameter count, the dataset (points and labels, to draw) and the
    plot extent. Every config option is listed in :class:`~neurograd.training.TrainingConfig`.
    """
    from neurograd.training import TrainingConfig, TrainingRun

    run = TrainingRun(TrainingConfig.from_dict(config))
    _session["training"] = run
    return {**run.describe(), "metrics": run.metrics()}


def training_step(n_steps: int = 1) -> dict:
    """Train for ``n_steps``; returns ``{step, loss, accuracy, grad_norm, diverged}``.

    Loss and accuracy are measured on the whole dataset; ``grad_norm`` is the last
    step's gradient norm before clipping.
    """
    run = _require("training")
    run.step(_steps(n_steps))
    return run.metrics()


def training_boundary(resolution: int = 100) -> dict:
    """Class probabilities over a grid covering the data, for the decision boundary."""
    return _require("training").boundary(resolution)


def training_health() -> dict:
    """Per-layer gradient statistics and warnings for the current model.

    Each warning carries a ``fix``: ``{label, config}``, the config options to change.
    """
    return _require("training").health()


def training_presets() -> list[dict]:
    """The "break it" presets: configs that reliably cause each training failure."""
    from neurograd.training import PRESETS

    return PRESETS


def race_create(config: dict | None = None) -> dict:
    """Start an optimizer race: like ``training_create``, plus an ``optimizers`` list of
    per-run overrides such as ``{"optimizer": "adam", "lr": 0.01}``."""
    from neurograd.training import Race

    race = Race(config)
    _session["race"] = race
    return {**race.describe(), "metrics": race.metrics()}


def race_step(n_steps: int = 1) -> dict:
    """Train every racer for ``n_steps``; returns their metrics in the order created."""
    race = _require("race")
    race.step(_steps(n_steps))
    return {"runs": race.metrics()}


def race_boundary(resolution: int = 60) -> dict:
    """One decision-boundary grid per racer, in the order created."""
    return {"boundaries": _require("race").boundary(resolution)}


FUNCTIONS = {
    "version": version,
    "expression_build": expression_build,
    "training_create": training_create,
    "training_step": training_step,
    "training_boundary": training_boundary,
    "training_health": training_health,
    "training_presets": training_presets,
    "race_create": race_create,
    "race_step": race_step,
    "race_boundary": race_boundary,
}


def dispatch(name: str, args_json: str = "{}") -> str:
    """Call ``FUNCTIONS[name](**args)`` and wrap the result or error as JSON."""
    try:
        fn = FUNCTIONS.get(name)
        if fn is None:
            raise LookupError(f"unknown function {name!r}")
        result = fn(**json.loads(args_json))
        return json.dumps({"ok": True, "result": result}, allow_nan=False)
    except ExpressionError as e:
        return json.dumps({"ok": False, "error": {"kind": "expression", **e.to_dict()}})
    except ConfigError as e:
        return json.dumps({"ok": False, "error": {"kind": "config", "message": str(e)}})
    except Exception as e:  # never let an error escape into the worker
        return json.dumps(
            {"ok": False, "error": {"kind": "internal", "message": f"{type(e).__name__}: {e}"}}
        )
