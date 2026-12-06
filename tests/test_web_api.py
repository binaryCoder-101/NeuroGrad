import json

import pytest

from neurograd import __version__, web_api


def call(name, **args):
    return json.loads(web_api.dispatch(name, json.dumps(args)))


def test_version():
    assert call("version") == {"ok": True, "result": {"version": __version__}}


def test_expression_build_single_neuron():
    reply = call(
        "expression_build",
        src="n = x1*w1 + x2*w2 + b\no = tanh(n)",
        values={"x1": 2, "x2": 0, "w1": -3, "w2": 1, "b": 6.8813735870195432},
    )
    assert reply["ok"]
    result = reply["result"]
    grads = {i["name"]: i["grad"] for i in result["inputs"]}
    assert grads == pytest.approx({"x1": -1.5, "w1": 1.0, "x2": 0.5, "w2": 0.0, "b": 0.5})
    # The graph is the forward state: grads not filled in yet.
    assert all(n["grad"] == 0.0 for n in result["graph"]["nodes"])
    assert result["frames"][0]["kind"] == "seed"


def test_expression_errors_come_back_as_data():
    reply = call("expression_build", src="tanh(x", values={})
    assert reply == {
        "ok": False,
        "error": {"kind": "expression", "message": reply["error"]["message"], "line": 1, "col": 5},
    }
    assert "Syntax error" in reply["error"]["message"]


def test_undefined_derivative_is_an_expression_error():
    reply = call("expression_build", src="x**0.5", values={"x": 0})
    assert reply["error"]["kind"] == "expression"
    assert "derivative is undefined" in reply["error"]["message"]


def test_unknown_function_and_bad_args_are_internal_errors():
    assert call("nope")["error"]["kind"] == "internal"
    reply = json.loads(web_api.dispatch("expression_build", "not json"))
    assert reply["error"]["kind"] == "internal"
    assert call("expression_build", wrong=1)["error"]["kind"] == "internal"


def test_replies_are_strict_json():
    out = web_api.dispatch("expression_build", json.dumps({"src": "exp(x)", "values": {"x": 700}}))
    json.loads(out, parse_constant=lambda c: pytest.fail(f"non-standard JSON constant {c}"))
