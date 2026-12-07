"""The gradient health panel's contract: every "break it" preset triggers its warning,
and the one-click fix attached to that warning makes it go away."""

import json

import pytest

from neurograd import web_api
from neurograd.training import PRESETS, TrainingConfig, suggest_fix

FAILURES = [p for p in PRESETS if p["kind"]]
CHECKPOINTS = [0, 50, 150, 300]


@pytest.fixture(autouse=True)
def fresh_session(monkeypatch):
    monkeypatch.setattr(web_api, "_session", {"training": None, "race": None})


def call(name, **args):
    reply = json.loads(web_api.dispatch(name, json.dumps(args)))
    assert reply["ok"], reply["error"]
    return reply["result"]


def warnings_during_training(config):
    """Warnings seen at each checkpoint of a 300-step run."""
    call("training_create", config=config)
    seen, done = [], 0
    for step in CHECKPOINTS:
        if step > done:
            call("training_step", n_steps=step - done)
            done = step
        seen.append(call("training_health")["warnings"])
    return seen


def test_presets_are_listed():
    presets = call("training_presets")
    assert [p["id"] for p in presets] == ["healthy", "exploding", "vanishing", "dead_relu"]
    for p in presets:
        TrainingConfig.from_dict(p["config"])  # every preset is a valid config


@pytest.mark.parametrize("seed", [0, 1])
def test_healthy_preset_stays_quiet(seed):
    assert all(found == [] for found in warnings_during_training({"seed": seed}))


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("preset", FAILURES, ids=[p["id"] for p in FAILURES])
def test_preset_triggers_its_warning_and_the_fix_clears_it(preset, seed):
    config = {**preset["config"], "seed": seed}
    seen = warnings_during_training(config)
    matching = [w for found in seen for w in found if w["kind"] == preset["kind"]]
    assert matching, f"{preset['id']} never warned: {seen}"

    fixed = {**config, **matching[0]["fix"]["config"]}
    after = warnings_during_training(fixed)
    assert all(w["kind"] != preset["kind"] for found in after for w in found), after
    assert call("training_step", n_steps=1)["accuracy"] >= 0.9


def test_fix_labels_describe_the_change():
    cfg = TrainingConfig.from_dict(PRESETS[3]["config"])  # dead ReLUs: relu, sgd, lr 3
    fix = suggest_fix("dead_relu", cfg)
    assert fix == {
        "label": "Use He initialization and lower the learning rate to 0.3",
        "config": {"init": "he", "lr": 0.3},
    }
    nan = suggest_fix("nan", cfg)
    assert nan["config"] == {"lr": 0.3, "clip": 1.0}
    assert nan["label"] == "Lower the learning rate to 0.3 and clip the gradient norm to 1"


def test_fixes_never_suggest_a_no_op():
    for kind in ["exploding", "nan", "vanishing", "dead_relu"]:
        for activation in ["tanh", "relu", "sigmoid"]:
            for init in ["default", "xavier", "he", "too_small", "too_large"]:
                cfg = TrainingConfig.from_dict(
                    {"activation": activation, "init": init, "clip": 1.0, "lr": 0.001}
                )
                fix = suggest_fix(kind, cfg)
                assert fix["config"], (kind, activation, init)
                changed = TrainingConfig.from_dict({**vars(cfg), **fix["config"]})
                assert changed != cfg
