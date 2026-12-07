"""The benchmark scripts: equal work across engines, and the one-command run."""

import csv
import importlib.util
import json
import platform
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

BENCH = Path(__file__).resolve().parent.parent / "bench"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"bench_{name}", BENCH / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run = _load("run")
plot = _load("plot")


@pytest.mark.parametrize("hidden,batch", [(4, 1), (4, 5), (16, 3)])
def test_engines_do_identical_work(hidden, batch):
    losses = run.check_equal_work(hidden, batch, ["torch", "tensor", "scalar"], steps=3)
    torch_losses = losses["torch"]
    assert torch_losses[0] != torch_losses[1], "the update step must change the weights"


def test_equal_work_check_catches_a_difference(monkeypatch):
    original = run.make_step

    def off_by_a_bit(engine, hidden, batch, seed=0):
        step = original(engine, hidden, batch, seed)
        return (lambda: step() + 1e-6) if engine == "tensor" else step

    monkeypatch.setattr(run, "make_step", off_by_a_bit)
    with pytest.raises(AssertionError, match="tensor loss"):
        run.check_equal_work(4, 2, ["torch", "tensor"])


@pytest.mark.parametrize("engine", ["scalar", "tensor", "torch"])
def test_marks_split_a_step_without_changing_it(engine):
    plain, marked = run.make_step(engine, 4, 3), run.make_step(engine, 4, 3)
    for _ in range(2):
        marks = []
        assert marked(marks) == plain()
        assert len(marks) == 2 and marks[0] <= marks[1]


def test_phases_add_up_to_a_step():
    steps = {e: run.make_step(e, 16, 8) for e in ("tensor", "torch")}
    result = run.measure_phases(steps, repeats=5, warmup_ns=1_000_000, run_ns=100_000)
    for phases in result.values():
        assert set(phases) == {"forward", "backward", "optimizer", "total"}
        parts = sum(phases[p]["median_us"] for p in ("forward", "backward", "optimizer"))
        assert parts == pytest.approx(phases["total"]["median_us"], rel=0.25)


def test_gc_off_restores_the_collector():
    import gc

    seen = {}
    fns = {"on": lambda: seen.setdefault("on", gc.isenabled()),
           "off": lambda: seen.setdefault("off", gc.isenabled())}
    run.measure(fns, repeats=3, warmup_ns=0, run_ns=10_000, gc_off={"off"})
    assert seen == {"on": True, "off": False}
    assert gc.isenabled()


@pytest.mark.parametrize("hidden", [4, 16, 64])
def test_param_count_matches_the_models(hidden):
    from neurograd.scalar import MLP as ScalarMLP
    from neurograd.tensor.nn import MLP

    model = MLP(2, [hidden, hidden, 3])
    assert sum(p.data.size for p in model.parameters()) == run.n_params(hidden)
    if hidden <= 16:
        assert len(ScalarMLP(2, [hidden, hidden, 3]).parameters()) == run.n_params(hidden)


def test_measure_interleaves_and_reports_ordered_percentiles():
    calls = []
    fns = {"fast": lambda: calls.append("fast"), "slow": lambda: calls.append(sum(range(1000)))}
    result = run.measure(fns, repeats=10, warmup_ns=0, run_ns=50_000)
    for stats in result.values():
        assert stats["repeats"] == 10 and stats["inner"] >= 1
        assert 0 < stats["p10_us"] <= stats["median_us"] <= stats["p90_us"]
    assert result["fast"]["median_us"] < result["slow"]["median_us"]
    timed = calls[calls.index("fast", 3):]  # after warm-up, the two take turns
    assert "fast" in timed[-result["fast"]["inner"] - result["slow"]["inner"]:]


def test_crossover_interpolates_in_log_space():
    tensor = [(4, 10, 100.0), (16, 100, 100.0), (64, 1000, 100.0)]
    torch = [(4, 10, 200.0), (16, 100, 50.0), (64, 1000, 25.0)]
    # log(torch/tensor) goes from log 2 to -log 2: the flip is halfway, at sqrt(10 * 100).
    assert plot.crossover(tensor, torch) == pytest.approx(10**1.5)
    assert plot.crossover(tensor, [(h, p, us / 4) for h, p, us in torch]) == 0
    assert plot.crossover(tensor, [(h, p, us * 10) for h, p, us in torch]) is None
    # A 5% lead is not enough when the margin is 10%.
    near_tie = [(4, 10, 200.0), (16, 100, 95.0), (64, 1000, 50.0)]
    assert plot.crossover(tensor, near_tie, margin=0.1) > 100
    assert plot.crossover(tensor, near_tie) < 100
    # PyTorch wins in the middle but loses again at the largest size: no lasting crossover.
    assert plot.crossover(tensor, [(4, 10, 200.0), (16, 100, 50.0), (64, 1000, 300.0)]) is None


def test_quick_run_end_to_end(tmp_path):
    pytest.importorskip("matplotlib")
    out, figures = tmp_path / "results", tmp_path / "figures"
    subprocess.run(
        [sys.executable, str(BENCH / "run.py"), "--quick", "--out", str(out),
         "--figures", str(figures)],
        check=True,
        capture_output=True,
    )
    with (out / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    steps = {(r["engine"], r["threads"]) for r in rows if r["benchmark"] == "train_step"}
    assert steps == {("scalar", "1"), ("tensor", "1"), ("torch", "1"),
                     ("tensor", "default"), ("torch", "default")}
    assert all(float(r["median_us"]) > 0 for r in rows)
    benchmarks = {r["benchmark"] for r in rows}
    assert {"op_add", "op_matmul", "phase_forward", "phase_backward", "phase_optimizer",
            "phase_total", "train_step_gc_on", "train_step_gc_off"} <= benchmarks

    env_text = (out / "environment.json").read_text()
    env = json.loads(env_text)
    assert env["dtype"] == "float64" and env["quick"] is True
    assert env["threads"]["1"]["torch_threads"] == 1
    host = platform.node()
    if len(host) >= 4:  # a very short name could match by coincidence
        assert host not in env_text, "the machine's hostname must not be published"

    for name in ("training_step.png", "per_op.png"):
        assert (figures / name).stat().st_size > 10_000


def test_blocked_mode_times_each_function_in_one_stretch():
    calls = []
    fns = {"a": lambda: calls.append("a"), "b": lambda: calls.append("b")}
    run.measure(fns, repeats=4, warmup_ns=0, run_ns=10_000, interleave=False)
    first_b = calls.index("b")
    assert "a" not in calls[first_b:], "every call to a happens before b starts"
