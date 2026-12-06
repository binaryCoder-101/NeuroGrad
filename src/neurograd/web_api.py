"""The web app's only entry point into NeuroGrad.

The browser calls :func:`dispatch` with a function name and JSON arguments and
gets a JSON string back, always shaped ``{"ok": true, "result": ...}`` or
``{"ok": false, "error": {...}}``. Keeping the boundary to strings in and out
means everything here can be tested with plain pytest, no browser needed.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from neurograd import __version__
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


FUNCTIONS = {
    "version": version,
    "expression_build": expression_build,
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
    except Exception as e:  # never let an error escape into the worker
        return json.dumps(
            {"ok": False, "error": {"kind": "internal", "message": f"{type(e).__name__}: {e}"}}
        )
