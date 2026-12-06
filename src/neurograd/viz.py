"""Export ``Value`` graphs for drawing, and record backpropagation step by step."""

from __future__ import annotations

import math
from collections.abc import Iterable

from neurograd.scalar.engine import Value

# One sentence per operation: the local derivative rule the step applies.
RULES = {
    "seed": "The output's gradient with respect to itself is 1. Backpropagation starts here.",
    "+": "Addition passes the gradient through unchanged to both inputs.",
    "*": "Multiplication: each input's gradient is the other input times out.grad.",
    "**": "Power rule: d(a^k)/da = k·a^(k-1).",
    "tanh": "d tanh(a)/da = 1 − tanh(a)²",
    "exp": "d exp(a)/da = exp(a)",
    "log": "d log(a)/da = 1/a",
    "relu": "ReLU passes the gradient through only where its input was positive.",
    "sigmoid": "d σ(a)/da = σ(a)·(1 − σ(a))",
}


def assign_ids(root: Value) -> dict[int, str]:
    """Stable ids ``n0, n1, ...`` in topological order, keyed by ``id(node)``."""
    return {id(n): f"n{i}" for i, n in enumerate(root.topological_order())}


def graph_to_dict(root: Value, inputs: Iterable[Value] = ()) -> dict:
    """The graph as plain data: nodes with label/data/grad/op/kind, and operand edges.

    ``kind`` is ``"input"`` for nodes in ``inputs``, ``"constant"`` for other
    leaves, and ``"op"`` for computed nodes. An operand used twice (``a * a``)
    gets two edges.
    """
    order = root.topological_order()
    ids = assign_ids(root)
    input_ids = {id(n) for n in inputs}
    nodes, edges = [], []
    for node in order:
        if node._children:
            kind = "op"
        else:
            kind = "input" if id(node) in input_ids else "constant"
        nodes.append(
            {
                "id": ids[id(node)],
                "label": node.label,
                "data": _number(node.data),
                "grad": _number(node.grad),
                "op": node._op,
                "kind": kind,
            }
        )
        for slot, child in enumerate(node._children):
            edges.append(
                {
                    "id": f"e{len(edges)}",
                    "source": ids[id(child)],
                    "target": ids[id(node)],
                    "slot": slot,
                }
            )
    return {"nodes": nodes, "edges": edges, "output": ids[id(root)]}


def backward_trace(root: Value) -> list[dict]:
    """Run backpropagation one node at a time and record what each step did.

    Returns a list of frames. The first frame seeds the output's gradient with 1;
    each following frame applies one node's chain rule to its operands. Every
    update records ``before``/``after`` grads, the local derivative and its
    formula, so a viewer can replay (or rewind) the whole pass. Leaves have
    nothing to propagate and get no frame. Afterwards the graph holds the same
    gradients ``root.backward()`` would produce.
    """
    order = root.topological_order()
    ids = {id(n): f"n{i}" for i, n in enumerate(order)}
    for node in order:
        node.grad = 0.0

    root.grad = 1.0
    frames = [
        {
            "node": ids[id(root)],
            "kind": "seed",
            "rule": RULES["seed"],
            "out_grad": 1.0,
            "updates": [
                {
                    "id": ids[id(root)],
                    "label": root.label,
                    "formula": "1",
                    "local": 1.0,
                    "contribution": 1.0,
                    "before": 0.0,
                    "after": 1.0,
                }
            ],
        }
    ]

    for node in reversed(order):
        if not node._children:
            continue
        out_grad = node.grad
        running = {id(c): c.grad for c in node._children}
        updates = []
        for slot, child in enumerate(node._children):
            local, formula = _local_derivative(node, slot)
            contribution = local * out_grad
            before = running[id(child)]
            running[id(child)] = before + contribution
            updates.append(
                {
                    "id": ids[id(child)],
                    "label": child.label,
                    "formula": formula,
                    "local": _number(local),
                    "contribution": _number(contribution),
                    "before": _number(before),
                    "after": _number(running[id(child)]),
                }
            )
        node._backward()
        frames.append(
            {
                "node": ids[id(node)],
                "kind": "chain",
                "op": node._op,
                "rule": RULES["**" if node._op.startswith("**") else node._op],
                "out_grad": _number(out_grad),
                "updates": updates,
            }
        )
    return frames


def _local_derivative(node: Value, slot: int) -> tuple[float, str]:
    """d(node)/d(operand ``slot``): its value and a formula written with node labels."""
    op = node._op
    a = node._children[slot]
    out = wrap_label(node.label)
    if op == "+":
        return 1.0, "1"
    if op == "*":
        other = node._children[1 - slot]
        return other.data, wrap_label(other.label)
    if op.startswith("**"):
        k = float(op[2:])
        return k * a.data ** (k - 1), f"{k:g}·{wrap_label(a.label)}^{k - 1:g}"
    if op == "tanh":
        return 1 - node.data**2, f"1 − {out}²"
    if op == "exp":
        return node.data, out
    if op == "log":
        return 1.0 / a.data, f"1/{wrap_label(a.label)}"
    if op == "relu":
        return (1.0 if node.data > 0 else 0.0), f"[{wrap_label(a.label)} > 0]"
    if op == "sigmoid":
        return node.data * (1 - node.data), f"{out}·(1 − {out})"
    raise ValueError(f"no derivative rule for op {op!r}")


def wrap_label(label: str) -> str:
    """Parenthesize compound labels so formulas built from them read correctly."""
    return label if label.replace(".", "").replace("_", "").isalnum() else f"({label})"


def _number(x) -> float | str:
    """JSON-safe number: floats as-is, non-finite values as strings."""
    x = float(x)
    return x if math.isfinite(x) else str(x)


def draw_dot(root: Value):
    """Draw the graph with graphviz (for notebooks). Requires the ``graphviz`` package."""
    from graphviz import Digraph

    dot = Digraph(format="svg", graph_attr={"rankdir": "LR"})
    for node in root.topological_order():
        uid = str(id(node))
        dot.node(
            name=uid,
            label=f"{{ {node.label} | data {node.data:.4f} | grad {node.grad:.4f} }}",
            shape="record",
        )
        if node._op:
            dot.node(name=uid + node._op, label=node._op)
            dot.edge(uid + node._op, uid)
        for child in node._children:
            dot.edge(str(id(child)), uid + node._op)
    return dot
