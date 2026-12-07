"""Benchmark NeuroGrad's scalar and tensor engines against PyTorch on the CPU.

One command runs everything and redraws the charts:

    python bench/run.py            # full run, a few minutes
    python bench/run.py --quick    # tiny smoke run (used by the tests)

Two benchmarks:

- **Per-op overhead**: a tiny ``add`` and ``matmul``. The math is trivial at this
  size, so the time is almost all fixed cost: Python dispatch, allocating the result,
  recording the autograd node.
- **Training step**: forward + backward + SGD update of a ``2 -> h -> h -> 3`` tanh
  MLP with cross-entropy loss, for several hidden widths ``h`` and batch sizes.

Fairness rules (see docs/bench/README.md):

- float64 in every engine.
- Two runs, each in a fresh subprocess: one with every library limited to one thread
  (``OMP_NUM_THREADS=1``, ``OPENBLAS_NUM_THREADS=1``, ``MKL_NUM_THREADS=1`` and
  ``torch.set_num_threads(1)``), one with each library's default thread count.
  The variables must be set before NumPy or PyTorch is imported, hence the subprocesses.
- Every engine starts from the same weights and data, and the script checks that
  they compute the same losses before timing anything.
- Warm-up, then the median of at least 30 timed runs. Fast operations are repeated
  inside each run so a run lasts about 2 ms, and the per-call time is reported.

Results go to ``bench/results/results.csv`` and ``bench/results/environment.json``;
the charts go to ``docs/bench/``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))  # benchmark the working tree, installed or not

RESULTS_DIR = ROOT / "bench" / "results"
FIGURES_DIR = ROOT / "docs" / "bench"

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
THREAD_MODES = ("1", "default")
PURE_PYTHON = ("python", "scalar")  # unaffected by thread settings: measured once

HIDDEN = [4, 16, 64, 256, 1024]
BATCHES = [1, 32, 256]
N_IN, N_CLASSES = 2, 3
LR = 0.01
REPEATS = 30
RUN_NS = 2_000_000  # repeat fast calls until one timed run lasts about this long
WARMUP_NS = 200_000_000
REWARM_LIMIT_NS = 100_000_000
# The scalar engine builds one graph node per multiply, per sample. Above this many
# (parameters x batch) a step takes seconds, so those configurations are skipped.
SCALAR_LIMIT = 150_000
# Sizes where a step is split into forward / backward / optimizer (one thread).
PHASE_SIZES = [(4, 1), (1024, 1)]
# Scalar-engine sizes re-timed with the garbage collector off.
GC_SIZES = [(16, 1), (16, 32), (4, 256)]
TOL = 1e-9

FIELDS = [
    "benchmark",
    "engine",
    "threads",
    "hidden",
    "batch",
    "params",
    "repeats",
    "inner",
    "median_us",
    "p10_us",
    "p90_us",
]


# ---- the work being timed -------------------------------------------------------


def n_params(hidden: int) -> int:
    sizes = [N_IN, hidden, hidden, N_CLASSES]
    return sum(sizes[i] * sizes[i + 1] + sizes[i + 1] for i in range(len(sizes) - 1))


def shared_setup(hidden: int, batch: int, seed: int = 0):
    """Weights as ``(nin, nout)`` arrays plus one batch of data, used by every engine."""
    import numpy as np

    rng = np.random.default_rng(seed)
    sizes = [N_IN, hidden, hidden, N_CLASSES]
    layers = []
    for nin, nout in zip(sizes, sizes[1:]):
        bound = 1 / np.sqrt(nin)
        layers.append((rng.uniform(-bound, bound, (nin, nout)), rng.uniform(-bound, bound, nout)))
    X = rng.normal(size=(batch, N_IN))
    y = rng.integers(0, N_CLASSES, size=batch)
    return layers, X, y


PHASES = ("forward", "backward", "optimizer")


def make_step(engine: str, hidden: int, batch: int, seed: int = 0):
    """A function that runs one training step and returns the loss it computed.

    ``step(marks)`` with a list appends a timestamp after ``zero_grad`` + forward and
    another after backward, so one real step can be split into its phases.
    """
    layers, X, y = shared_setup(hidden, batch, seed)
    build = {"scalar": _scalar_step, "tensor": _tensor_step, "torch": _torch_step}[engine]
    return build(layers, X, y)


def _mark(marks):
    if marks is not None:
        marks.append(time.perf_counter_ns())


def _scalar_step(layers, X, y):
    from neurograd.optim import SGD
    from neurograd.scalar import MLP

    model = MLP(N_IN, [b.size for _, b in layers], activation="tanh")
    for layer, (W, b) in zip(model.layers, layers):
        for j, neuron in enumerate(layer.neurons):
            for i, w in enumerate(neuron.w):
                w.data = float(W[i, j])
            neuron.b.data = float(b[j])
    opt = SGD(model.parameters(), lr=LR)
    xs, ys = X.tolist(), y.tolist()

    def step(marks=None):
        opt.zero_grad()
        losses = []
        for x, target in zip(xs, ys):
            logits = model(x)
            shift = max(v.data for v in logits)  # a constant: log-sum-exp trick
            log_z = sum((v - shift).exp() for v in logits).log()
            losses.append(log_z - (logits[target] - shift))
        loss = sum(losses) * (1 / len(losses))
        _mark(marks)
        loss.backward()
        _mark(marks)
        opt.step()
        return loss.data

    return step


def _tensor_step(layers, X, y):
    from neurograd.optim import SGD
    from neurograd.tensor import Tensor
    from neurograd.tensor import functional as F
    from neurograd.tensor.nn import MLP, Linear

    model = MLP(N_IN, [b.size for _, b in layers], activation="tanh")
    for layer, (W, b) in zip([m for m in model if isinstance(m, Linear)], layers):
        layer.weight.data = W.copy()
        layer.bias.data = b.copy()
    opt = SGD(model.parameters(), lr=LR)
    inputs = Tensor(X)

    def step(marks=None):
        opt.zero_grad()
        loss = F.cross_entropy(model(inputs), y)
        _mark(marks)
        loss.backward()
        _mark(marks)
        opt.step()
        return loss.item()

    return step


def _torch_step(layers, X, y):
    import torch

    mods = []
    for i, (W, b) in enumerate(layers):
        lin = torch.nn.Linear(*W.shape, dtype=torch.float64)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(W.T))
            lin.bias.copy_(torch.from_numpy(b))
        mods.append(lin)
        if i < len(layers) - 1:
            mods.append(torch.nn.Tanh())
    model = torch.nn.Sequential(*mods)
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    inputs, targets = torch.from_numpy(X), torch.from_numpy(y)

    def step(marks=None):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(inputs), targets)
        _mark(marks)
        loss.backward()
        _mark(marks)
        opt.step()
        return loss.item()

    return step


def check_equal_work(hidden: int, batch: int, engines, steps: int = 2) -> dict[str, list[float]]:
    """Run a few steps in each engine from identical starting points; losses must agree.

    Equal losses after the first step means the forward passes match; equal losses
    after later steps means the gradients and updates match too.
    """
    losses = {}
    for e in engines:
        step = make_step(e, hidden, batch)
        losses[e] = [step() for _ in range(steps)]
    ref = losses[engines[0]]
    for e in engines[1:]:
        for a, b in zip(ref, losses[e]):
            if abs(a - b) > TOL * max(1.0, abs(a)):
                raise AssertionError(
                    f"h={hidden} batch={batch}: {engines[0]} loss {a!r} != {e} loss {b!r}"
                )
    return losses


def op_functions(op: str):
    """``{engine: zero-argument function}`` performing one tiny ``op``."""
    import numpy as np
    import torch

    from neurograd.scalar import Value
    from neurograd.tensor import Tensor

    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(4, 4)), rng.normal(size=(4, 4))
    ta, tb = Tensor(A, requires_grad=True), Tensor(B, requires_grad=True)
    pa = torch.tensor(A, requires_grad=True)
    pb = torch.tensor(B, requires_grad=True)
    if op == "add":
        fa, fb = 1.5, -0.25
        va, vb = Value(fa), Value(fb)
        return {
            "python": lambda: fa + fb,
            "scalar": lambda: va + vb,
            "numpy": lambda: A + B,
            "tensor": lambda: ta + tb,
            "torch": lambda: pa + pb,
        }
    if op == "matmul":
        return {
            "numpy": lambda: A @ B,
            "tensor": lambda: ta @ tb,
            "torch": lambda: pa @ pb,
        }
    if op == "matmul_big":
        # The largest matmul in the h=1024, batch 256 step: overhead is now negligible,
        # so this compares the BLAS libraries (OpenBLAS in NumPy, MKL in PyTorch).
        X, W = rng.normal(size=(256, 1024)), rng.normal(size=(1024, 1024))
        tx, tw = Tensor(X), Tensor(W, requires_grad=True)
        px, pw = torch.tensor(X), torch.tensor(W, requires_grad=True)
        return {
            "numpy": lambda: X @ W,
            "tensor": lambda: tx @ tw,
            "torch": lambda: px @ pw,
        }
    raise ValueError(op)


# ---- timing ---------------------------------------------------------------------


def _stats(times: list[float], inner: int) -> dict:
    q = statistics.quantiles(times, n=10, method="inclusive")
    return {
        "repeats": len(times),
        "inner": inner,
        "median_us": statistics.median(times),
        "p10_us": q[0],
        "p90_us": q[-1],
    }


def _calibrate(fns: dict, warmup_ns: int, run_ns: int, call) -> dict[str, tuple[int, float]]:
    """Warm each function up with ``call(name, fn)``.

    Returns ``{name: (calls per ~run_ns run, ns per call)}``.
    """
    clock = time.perf_counter_ns
    out = {}
    for name, fn in fns.items():
        start, calls = clock(), 0
        while calls < 3 or clock() - start < warmup_ns:
            call(name, fn)
            calls += 1
        per_call = (clock() - start) / calls
        out[name] = (max(1, int(run_ns // max(per_call, 1))), per_call)
    return out


def measure(
    fns: dict,
    repeats: int,
    warmup_ns: int = WARMUP_NS,
    run_ns: int = RUN_NS,
    gc_off=(),
    interleave: bool = True,
) -> dict[str, dict]:
    """Time several functions against each other: ``{name: stats}`` in microseconds per call.

    After a warm-up, each timed run repeats a function enough times to last about
    ``run_ns``. With ``interleave`` the functions take turns, one run each per round,
    for ``repeats`` rounds: the OS can move the process between fast and slow cores
    (this CPU has both), and taking turns means every function sees the same
    conditions instead of one of them getting all the slow seconds. Taking turns
    also evicts each function's arrays from the CPU caches, so each timed run starts
    with one untimed call to warm them again, as they would be in a training loop
    (skipped for calls over ``REWARM_LIMIT_NS``, where it would barely matter).

    Without ``interleave`` each function gets its own block of runs. The
    default-threads run needs that: NumPy's and PyTorch's thread pools keep their
    threads spinning for a while after each job, and alternating between the two
    libraries leaves them fighting over the cores.

    The garbage collector normally stays on: both NeuroGrad engines create reference
    cycles (each node's backward closure points at the node), and collecting them is
    part of what a real training loop pays. Functions named in ``gc_off`` run with it
    disabled, with a collection after each run (not timed), to show what it costs.
    """
    if not interleave and len(fns) > 1:
        return {
            name: measure({name: fn}, repeats, warmup_ns, run_ns, gc_off)[name]
            for name, fn in fns.items()
        }
    clock = time.perf_counter_ns
    gc_off = set(gc_off)
    rewarm = len(fns) > 1

    def run(name, fn, n):
        if name in gc_off:
            gc.disable()
        try:
            t0 = clock()
            for _ in range(n):
                fn()
            return clock() - t0
        finally:
            gc.enable()
            if name in gc_off:
                gc.collect()

    plan = _calibrate(fns, warmup_ns, run_ns, lambda name, fn: run(name, fn, 1))
    times = {name: [] for name in fns}
    for _ in range(repeats):
        for name, fn in fns.items():
            inner, per_call = plan[name]
            if rewarm and per_call < REWARM_LIMIT_NS:
                run(name, fn, 1)
            times[name].append(run(name, fn, inner) / inner / 1000)
    return {name: _stats(times[name], plan[name][0]) for name in fns}


def measure_phases(
    steps: dict, repeats: int, warmup_ns: int = WARMUP_NS, run_ns: int = RUN_NS
) -> dict[str, dict]:
    """Split training steps into ``zero_grad`` + forward, backward and optimizer.

    Timestamps are taken inside each step, between the phases, so the parts and the
    ``total`` all come from the same steps. Engines take turns, with an untimed
    re-warming step, as in ``measure``. Returns ``{name: {phase: stats}}``, each over
    every individual step.
    """
    clock = time.perf_counter_ns
    plan = _calibrate(steps, warmup_ns, run_ns, lambda name, step: step())
    samples = {name: {p: [] for p in (*PHASES, "total")} for name in steps}
    for _ in range(repeats):
        for name, step in steps.items():
            inner, per_call = plan[name]
            if len(steps) > 1 and per_call < REWARM_LIMIT_NS:
                step()
            for _ in range(inner):
                marks = [clock()]
                step(marks)
                marks.append(clock())
                for phase, a, b in zip(PHASES, marks, marks[1:]):
                    samples[name][phase].append((b - a) / 1000)
                samples[name]["total"].append((marks[-1] - marks[0]) / 1000)
    return {
        name: {phase: _stats(times, 1) for phase, times in phases.items()}
        for name, phases in samples.items()
    }


# ---- worker: runs in a subprocess with the thread settings already applied -------


def blas_threads() -> int | None:
    """NumPy's OpenBLAS thread count, if this NumPy build exposes it (best effort)."""
    import ctypes
    import glob

    import numpy as np

    libs = Path(np.__file__).parent.parent / "numpy.libs"
    for path in glob.glob(str(libs / "libscipy_openblas*.so")):
        lib = ctypes.CDLL(path)
        for name in ("scipy_openblas_get_num_threads64_", "openblas_get_num_threads"):
            if hasattr(lib, name):
                return int(getattr(lib, name)())
    return None


def worker(threads: str, quick: bool, out: Path):
    import torch

    if threads == "1":
        torch.set_num_threads(1)
    hidden = [4, 16] if quick else HIDDEN
    batches = [1, 8] if quick else BATCHES
    repeats = 5 if quick else REPEATS
    timing = {"warmup_ns": 10_000_000, "run_ns": 200_000} if quick else {}
    single = threads == "1"
    rows = []

    def record(benchmark, engine, hidden_=None, batch=None, params=None, **stats):
        row = {
            "benchmark": benchmark,
            "engine": engine,
            "threads": threads,
            "hidden": hidden_,
            "batch": batch,
            "params": params,
            **stats,
        }
        rows.append(row)
        log(
            f"[threads={threads}] {benchmark:<9} {engine:<7} "
            + (f"h={hidden_:<5} batch={batch:<4} " if hidden_ else "")
            + f"{stats['median_us']:>12.2f} us"
        )

    for op in ("add", "matmul", "matmul_big"):
        if op == "matmul_big" and quick:
            continue
        fns = {e: fn for e, fn in op_functions(op).items() if single or e not in PURE_PYTHON}
        for engine, stats in measure(fns, repeats, interleave=single, **timing).items():
            record(f"op_{op}", engine, **stats)

    if single:
        for h, batch in [(4, 1)] if quick else PHASE_SIZES:
            steps = {e: make_step(e, h, batch) for e in ("tensor", "torch")}
            for engine, phases in measure_phases(steps, repeats, **timing).items():
                for phase, stats in phases.items():
                    record(f"phase_{phase}", engine, h, batch, n_params(h), **stats)
        for h, batch in [(4, 1)] if quick else GC_SIZES:
            fns = {"on": make_step("scalar", h, batch), "off": make_step("scalar", h, batch)}
            for mode, stats in measure(fns, repeats, gc_off={"off"}, **timing).items():
                record(f"train_step_gc_{mode}", "scalar", h, batch, n_params(h), **stats)

    for h in hidden:
        for batch in batches:
            params = n_params(h)
            engines = ["torch", "tensor"]
            if single and params * batch <= SCALAR_LIMIT:
                engines.append("scalar")
            check_equal_work(h, batch, engines)
            steps = {e: make_step(e, h, batch) for e in engines}
            stats = measure(steps, repeats, interleave=single, **timing)
            for engine in engines:
                record("train_step", engine, h, batch, params, **stats[engine])

    info = {"torch_threads": torch.get_num_threads(), "numpy_blas_threads": blas_threads()}
    out.write_text(json.dumps({"rows": rows, "threads": info}))


def log(msg: str):
    print(msg, file=sys.stderr, flush=True)


# ---- parent: one subprocess per thread setting, then CSV, environment, charts ----


def environment(thread_info: dict, quick: bool) -> dict:
    import numpy as np
    import torch

    import neurograd

    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    blas = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
    return {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "quick": quick,
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numpy_blas": f"{blas.get('name', '?')} {blas.get('version', '')}".strip(),
        "torch": torch.__version__,
        "neurograd": neurograd.__version__,
        "dtype": "float64",
        "repeats": 5 if quick else REPEATS,
        "threads": thread_info,
    }


def run_all(quick: bool, out_dir: Path, figures_dir: Path | None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, thread_info = [], {}
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for mode in THREAD_MODES:
            env = {k: v for k, v in os.environ.items() if k not in THREAD_VARS}
            if mode == "1":
                env.update({k: "1" for k in THREAD_VARS})
            result = Path(tmp) / f"{mode}.json"
            cmd = [sys.executable, __file__, "--worker", mode, "--result", str(result)]
            subprocess.run(cmd + (["--quick"] if quick else []), env=env, check=True)
            data = json.loads(result.read_text())
            rows += data["rows"]
            thread_info[mode] = data["threads"]

    csv_path = out_dir / "results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(row[k]) for k in FIELDS})
    env_path = out_dir / "environment.json"
    env_path.write_text(json.dumps(environment(thread_info, quick), indent=2) + "\n")
    log(f"wrote {csv_path} and {env_path} in {time.time() - started:.0f} s")

    if figures_dir is not None:
        sys.path.insert(0, str(Path(__file__).parent))
        import plot

        plot.main(out_dir, figures_dir)
    return csv_path


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return v


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="tiny sizes, 5 repeats (smoke test)")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR, help="where the CSV goes")
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR, help="where charts go")
    parser.add_argument("--no-plot", action="store_true", help="skip drawing the charts")
    parser.add_argument("--worker", choices=THREAD_MODES, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        worker(args.worker, args.quick, args.result)
    else:
        run_all(args.quick, args.out, None if args.no_plot else args.figures)


if __name__ == "__main__":
    main()
