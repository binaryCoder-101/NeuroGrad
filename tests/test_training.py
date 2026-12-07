"""Training mode, driven only through web_api.dispatch, the way the browser does it."""

import base64
import json

import numpy as np
import pytest

from neurograd import web_api


@pytest.fixture(autouse=True)
def fresh_session(monkeypatch):
    monkeypatch.setattr(web_api, "_session", {"training": None, "race": None})


def call(name, **args):
    # dispatch serializes with allow_nan=False, so every reply is strict JSON.
    reply = json.loads(web_api.dispatch(name, json.dumps(args)))
    assert reply["ok"], reply["error"]
    return reply["result"]


def error(name, **args):
    reply = json.loads(web_api.dispatch(name, json.dumps(args)))
    assert not reply["ok"]
    return reply["error"]


def train(n, per_call=100):
    for _ in range(n // per_call):
        metrics = call("training_step", n_steps=per_call)
    return metrics


def test_create_describes_the_session():
    result = call("training_create", config={"n_samples": 90, "hidden": [8]})
    assert result["n_params"] == (2 * 8 + 8) + (8 * 3 + 3)
    assert result["classes"] == 3
    assert len(result["points"]) == len(result["labels"]) == 90
    assert sorted(set(result["labels"])) == [0, 1, 2]
    x0, x1, y0, y1 = result["extent"]
    pts = np.array(result["points"])
    assert x0 < pts[:, 0].min() and pts[:, 0].max() < x1
    assert y0 < pts[:, 1].min() and pts[:, 1].max() < y1
    assert result["metrics"]["step"] == 0
    assert result["config"]["optimizer"] == "adam"


def test_default_config_learns_the_three_class_spiral():
    call("training_create", config={})
    metrics = train(1000)
    assert metrics["step"] == 1000
    assert metrics["accuracy"] >= 0.95
    assert metrics["loss"] < 0.2
    assert metrics["grad_norm"] > 0 and not metrics["diverged"]


@pytest.mark.parametrize("loss", ["cross_entropy", "bce", "hinge"])
@pytest.mark.parametrize("optimizer,lr", [("sgd", 0.5), ("momentum", 0.1), ("adam", 0.02)])
def test_every_loss_and_optimizer_learns_moons(loss, optimizer, lr):
    call(
        "training_create",
        config={
            "dataset": "moons",
            "noise": 0.1,
            "loss": loss,
            "optimizer": optimizer,
            "lr": lr,
            "n_samples": 100,
        },
    )
    assert train(400)["accuracy"] >= 0.9


def test_minibatches_and_clipping():
    call("training_create", config={"batch_size": 16, "clip": 1.0, "optimizer": "sgd", "lr": 0.1})
    run = web_api._session["training"]
    start = [p.data.copy() for p in run.params]
    metrics = call("training_step", n_steps=1)
    moved = np.sqrt(sum(((p.data - s) ** 2).sum() for p, s in zip(run.params, start)))
    # Clipping caps the gradient norm at 1, so one SGD step moves at most lr * 1.
    assert moved <= 0.1 + 1e-9
    assert metrics["step"] == 1
    assert train(300, per_call=50)["step"] == 301


def decode(boundary):
    """The page's decoding: base64 bytes, one per probability, scaled to 0..255."""
    raw = np.frombuffer(base64.b64decode(boundary["probs"]), dtype=np.uint8) / 255
    n, c = boundary["resolution"], boundary["classes"]
    return raw.reshape(n, n, c)


def test_boundary_is_a_probability_grid():
    call("training_create", config={"n_classes": 4, "n_samples": 100})
    call("training_step", n_steps=20)
    result = call("training_boundary", resolution=12)
    assert result["resolution"] == 12 and result["classes"] == 4
    probs = decode(result)
    # Each byte is rounded by at most half a step, so 4 of them sum to 1 within 2/255.
    np.testing.assert_allclose(probs.sum(axis=2), 1.0, atol=2 / 255)


def test_boundary_grid_orientation():
    """Row 0 is the top of the plot (largest y), column 0 the left (smallest x)."""
    call("training_create", config={})
    call("training_step", n_steps=50)
    result = call("training_boundary", resolution=9)
    probs = decode(result)
    x0, x1, y0, y1 = result["extent"]
    run = web_api._session["training"]
    corners = np.array([[x0, y1], [x1, y1], [x0, y0], [x1, y0]])
    expected = run.probabilities(corners)
    actual = np.array([probs[0, 0], probs[0, -1], probs[-1, 0], probs[-1, -1]])
    np.testing.assert_allclose(actual, expected, atol=0.5 / 255 + 1e-12)


def test_boundary_for_binary_losses():
    for loss in ["bce", "hinge"]:
        call("training_create", config={"dataset": "xor", "loss": loss})
        probs = decode(call("training_boundary", resolution=5))
        np.testing.assert_allclose(probs.sum(axis=2), 1.0, atol=1 / 255)


def test_health_report():
    call(
        "training_create",
        config={"activation": "relu", "init": "too_large", "hidden": [16, 16, 16]},
    )
    health = call("training_health")
    assert health["step"] == 0 and len(health["layers"]) == 4
    assert "exploding" in [w["kind"] for w in health["warnings"]]
    call("training_step", n_steps=5)
    health = call("training_health")
    assert all(layer["update_ratio"] is not None for layer in health["layers"])


def test_health_does_not_change_training():
    call("training_create", config={"seed": 5})
    call("training_step", n_steps=10)
    call("training_health")
    with_health = call("training_step", n_steps=10)
    call("training_create", config={"seed": 5})
    call("training_step", n_steps=10)
    without = call("training_step", n_steps=10)
    assert with_health == without


def test_divergence_is_reported_not_crashed():
    call("training_create", config={})
    web_api._session["training"].model[0].weight.data[:] = np.inf
    metrics = call("training_step", n_steps=10)
    assert metrics["diverged"] and metrics["loss"] is None and metrics["accuracy"] is None
    assert metrics["step"] == 0
    assert [w["kind"] for w in call("training_health")["warnings"]] == ["nan"]
    call("training_boundary", resolution=8)  # still valid JSON


@pytest.mark.parametrize(
    "config,needle",
    [
        ({"datset": "moons"}, "unknown config option"),
        ({"dataset": "mnist"}, "dataset must be one of"),
        ({"loss": "bce"}, "only works with 2 classes"),
        ({"hidden": []}, "hidden"),
        ({"hidden": [16, 500]}, "hidden"),
        ({"lr": -1}, "lr"),
        ({"n_samples": 5}, "n_samples"),
        ({"lr": "fast"}, "invalid config"),
        ({"clip": -1}, "clip"),
    ],
)
def test_config_errors(config, needle):
    err = error("training_create", config=config)
    assert err["kind"] == "config" and needle in err["message"]


def test_calls_before_create_are_config_errors():
    for name in [
        "training_step",
        "training_boundary",
        "training_health",
        "race_step",
        "race_boundary",
    ]:
        assert error(name)["kind"] == "config"
    call("training_create", config={})
    assert "n_steps" in error("training_step", n_steps=0)["message"]


def test_race_runs_optimizers_from_the_same_start():
    created = call("race_create", config={"n_samples": 120})
    labels = [r["label"] for r in created["runs"]]
    assert labels == ["SGD (lr 0.3)", "Momentum (lr 0.1)", "Adam (lr 0.01)"]
    start = created["metrics"]
    assert len({m["loss"] for m in start}) == 1  # identical initial weights

    runs = call("race_step", n_steps=50)["runs"]
    assert [r["step"] for r in runs] == [50, 50, 50]
    assert len({r["loss"] for r in runs}) == 3
    assert all(r["loss"] < start[0]["loss"] for r in runs)


def test_race_with_custom_optimizers():
    created = call(
        "race_create",
        config={
            "dataset": "moons",
            "optimizers": [
                {"optimizer": "sgd", "lr": 1.0, "label": "fast SGD"},
                {"optimizer": "adam", "lr": 0.01},
            ],
        },
    )
    assert [r["label"] for r in created["runs"]] == ["fast SGD", "Adam (lr 0.01)"]
    assert error("race_create", config={"optimizers": [{"optimizer": "lion"}]})["kind"] == "config"


def test_race_boundaries():
    call("race_create", config={})
    boundaries = call("race_boundary", resolution=6)["boundaries"]
    assert len(boundaries) == 3
    # Identical starting weights, so identical starting boundaries.
    assert len({b["probs"] for b in boundaries}) == 1
    call("race_step", n_steps=10)
    boundaries = call("race_boundary", resolution=6)["boundaries"]
    assert len({b["probs"] for b in boundaries}) == 3


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_adam_wins_the_default_race(seed):
    """Each optimizer at the learning rate the playground suggests for it."""
    call("race_create", config={"seed": seed})
    reached = {}
    for chunk in range(1, 21):
        for run in call("race_step", n_steps=50)["runs"]:
            if run["accuracy"] >= 0.95:
                reached.setdefault(run["optimizer"], chunk * 50)
    assert reached["adam"] < reached["momentum"] < reached["sgd"]
