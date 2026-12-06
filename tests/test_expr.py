import pytest

from neurograd.expr import MAX_GRAPH_NODES, ExpressionError, parse_expression

NEURON = "n = x1*w1 + x2*w2 + b\no = tanh(n)"
NEURON_VALUES = {"x1": 2.0, "x2": 0.0, "w1": -3.0, "w2": 1.0, "b": 6.8813735870195432}


def test_single_neuron_matches_notebook():
    parsed = parse_expression(NEURON, NEURON_VALUES)
    parsed.output.backward()
    grads = {name: v.grad for name, v in parsed.inputs.items()}
    assert parsed.output.data == pytest.approx(0.7071067811865476)
    assert grads == pytest.approx({"x1": -1.5, "w1": 1.0, "x2": 0.5, "w2": 0.0, "b": 0.5})


def test_inputs_in_order_of_first_use():
    parsed = parse_expression(NEURON, NEURON_VALUES)
    assert list(parsed.inputs) == ["x1", "w1", "x2", "w2", "b"]


def test_assignment_names_label_nodes():
    parsed = parse_expression(NEURON, NEURON_VALUES)
    labels = {n.label for n in parsed.output.topological_order()}
    assert {"n", "o", "x1 * w1"} <= labels


def test_missing_values_default_to_one():
    parsed = parse_expression("a * b", {"a": 3})
    assert parsed.output.data == 3.0


def test_same_name_is_the_same_node():
    parsed = parse_expression("a*a + a", {"a": 3.0})
    parsed.output.backward()
    assert parsed.inputs["a"].grad == pytest.approx(2 * 3.0 + 1)


def test_every_operator_and_function():
    src = "y = -a + b - a/b + a**2 + b**-1 + tanh(a) + exp(b) + log(b) + relu(a) + sigmoid(a)"
    parsed = parse_expression(src, {"a": 0.5, "b": 2.0})
    parsed.output.backward()
    assert all(isinstance(v.grad, float) for v in parsed.inputs.values())


def test_engine_helper_nodes_get_labels():
    parsed = parse_expression("a - b", {"a": 1, "b": 2})
    assert all(n.label for n in parsed.output.topological_order())


def test_exponent_variants():
    assert parse_expression("x**2", {"x": 3}).output.data == 9
    assert parse_expression("x**-1", {"x": 4}).output.data == 0.25
    assert parse_expression("x**0.5", {"x": 9}).output.data == 3
    assert parse_expression("x**2.0", {"x": 3}).output._op == "**2"


@pytest.mark.parametrize(
    "src,fragment",
    [
        ("", "Type a formula"),
        ("x +", "Syntax error"),
        ("__import__('os').system('ls')", "Unknown function"),
        ("x.real", "isn't supported"),
        ("(lambda: 1)()", "Unknown function"),
        ("[x for x in y]", "isn't supported"),
        ("x if y else z", "isn't supported"),
        ("x % 2", "Only + - * / and **"),
        ("x ** y", "Exponents must be plain numbers"),
        ("tanh(x, y)", "exactly one argument"),
        ("tanh(x=1)", "exactly one argument"),
        ("tanh + 1", "is a function"),
        ("'hello'", "isn't a number"),
        ("True + x", "isn't a number"),
        ("a, b = 1, 2", "single name"),
        ("x += 1", "Each line must be"),
        ("import os", "Each line must be"),
        ("x\ny = x", "Only the last line"),
        ("n = x\nn = x + 1", "only renames"),
        ("n = x + 1\nn = x + 2", "already defined"),
        ("n = n + 1", "already used as an input"),
    ],
)
def test_rejects_bad_input(src, fragment):
    with pytest.raises(ExpressionError, match=fragment.replace("+", r"\+").replace("*", r"\*")):
        parse_expression(src)


@pytest.mark.parametrize(
    "src,values,fragment",
    [
        ("log(x)", {"x": -1}, "undefined"),
        ("1 / x", {"x": 0}, "divides by zero"),
        ("x**-1", {"x": 0}, "divides by zero"),
        ("exp(x)", {"x": 1000}, "too large"),
        ("x**0.5", {"x": -4}, "fractional power"),
        ("x * 2", {"x": "abc"}, "must be a number"),
    ],
)
def test_math_errors_are_friendly(src, values, fragment):
    with pytest.raises(ExpressionError, match=fragment):
        parse_expression(src, values)


def test_errors_point_at_line_and_column():
    with pytest.raises(ExpressionError) as info:
        parse_expression("a = x * 2\nb = log(a - 10)", {"x": 1})
    assert (info.value.line, info.value.col) == (2, 5)


def test_graph_size_limit():
    src = " + ".join(f"x{i}" for i in range(MAX_GRAPH_NODES))
    with pytest.raises(ExpressionError, match="graph view shows at most"):
        parse_expression(src)


def test_syntax_size_limit():
    with pytest.raises(ExpressionError, match="too long"):
        parse_expression(" + ".join(["x"] * 200))
