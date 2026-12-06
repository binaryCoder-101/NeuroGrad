import pytest

from neurograd import Value
from neurograd.expr import parse_expression
from neurograd.viz import backward_trace, graph_to_dict

PRESETS = [
    ("n = x1*w1 + x2*w2 + b\no = tanh(n)", {"x1": 2, "x2": 0, "w1": -3, "w2": 1, "b": 6.88}),
    ("n = x1*w1 + x2*w2 + b\ne = exp(2*n)\no = (e - 1) / (e + 1)", {"x1": 2, "w1": -3, "b": 6.88}),
    ("a*a + a", {"a": 3}),
    ("sigmoid(w*x + b)", {"w": 1.5, "x": 2, "b": -1}),
    ("loss = (relu(w*x + b) - y)**2", {"w": 0.5, "x": 2, "b": 0.1, "y": 1}),
    ("log(x) + x**0.5 - 1/x", {"x": 2.5}),
]


@pytest.mark.parametrize("src,values", PRESETS)
def test_trace_ends_with_same_grads_as_backward(src, values):
    a = parse_expression(src, values)
    a.output.backward()
    expected = [n.grad for n in a.output.topological_order()]

    b = parse_expression(src, values)
    frames = backward_trace(b.output)
    assert [n.grad for n in b.output.topological_order()] == expected

    # Replaying the frames' "after" values reproduces the same grads.
    replay = {}
    for frame in frames:
        for u in frame["updates"]:
            replay[u["id"]] = u["after"]
    graph = graph_to_dict(b.output)
    final = [replay.get(n["id"], 0.0) for n in graph["nodes"]]
    assert final == expected


def test_updates_chain_before_and_after():
    parsed = parse_expression("a*a + a", {"a": 3})
    for frame in backward_trace(parsed.output):
        for u in frame["updates"]:
            assert u["after"] == pytest.approx(u["before"] + u["contribution"])
            assert u["contribution"] == pytest.approx(u["local"] * frame["out_grad"])


def test_reused_operand_gets_two_updates_in_one_frame():
    parsed = parse_expression("a * a", {"a": 3})
    frames = backward_trace(parsed.output)
    mul = frames[1]
    assert [u["label"] for u in mul["updates"]] == ["a", "a"]
    assert [u["after"] for u in mul["updates"]] == [3.0, 6.0]


def test_frame_order_and_formulas():
    parsed = parse_expression("n = x*w\no = tanh(n)", {"x": 2, "w": 0.5})
    frames = backward_trace(parsed.output)
    assert [f["kind"] for f in frames] == ["seed", "chain", "chain"]
    assert frames[1]["op"] == "tanh" and frames[1]["updates"][0]["formula"] == "1 − o²"
    assert [u["formula"] for u in frames[2]["updates"]] == ["w", "x"]


def test_graph_to_dict_shape():
    x = Value(2.0, label="x")
    y = x * x + 1
    y.label = "y"
    graph = graph_to_dict(y, inputs=[x])
    kinds = {n["label"]: n["kind"] for n in graph["nodes"]}
    assert kinds["x"] == "input" and kinds["y"] == "op"
    assert graph["output"] == graph["nodes"][-1]["id"]
    # x feeds the multiplication twice: two edges with different slots.
    mul_id = next(n["id"] for n in graph["nodes"] if n["op"] == "*")
    slots = [e["slot"] for e in graph["edges"] if e["target"] == mul_id]
    assert sorted(slots) == [0, 1]


def test_non_finite_numbers_become_strings():
    graph = graph_to_dict(Value(float("inf")))
    assert graph["nodes"][0]["data"] == "inf"
