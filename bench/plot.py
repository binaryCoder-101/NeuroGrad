"""Draw the benchmark charts from ``bench/results/`` into ``docs/bench/``.

``python bench/run.py`` calls this at the end; run it on its own to redraw the
charts without re-measuring:

    python bench/plot.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "bench" / "results"
FIGURES_DIR = ROOT / "docs" / "bench"

# Categorical slots 1-3 of the docs palette, in fixed order; baselines stay neutral.
COLORS = {"tensor": "#257de0", "torch": "#f47230", "scalar": "#00b894"}
BASELINE = "#9c9c9c"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {
    "python": "Python float",
    "numpy": "NumPy, no autograd",
    "scalar": "NeuroGrad scalar",
    "tensor": "NeuroGrad tensor",
    "torch": "PyTorch",
}
STYLES = {"1": "-", "default": "--"}


def load(results_dir: Path):
    with (results_dir / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("hidden", "batch", "params"):
            row[key] = int(row[key]) if row[key] else None
        for key in ("median_us", "p10_us", "p90_us"):
            row[key] = float(row[key])
    env = json.loads((results_dir / "environment.json").read_text())
    return rows, env


def training_series(rows):
    """``{(batch, engine, threads): [(hidden, params, median_us), ...]}``.

    The scalar engine is pure Python and only measured in the one-thread run.
    """
    series = defaultdict(list)
    for r in rows:
        if r["benchmark"] == "train_step":
            series[(r["batch"], r["engine"], r["threads"])].append(
                (r["hidden"], r["params"], r["median_us"])
            )
    for points in series.values():
        points.sort()
    return series


MARGIN = 0.10  # differences smaller than this are within run-to-run noise


def crossover(tensor, torch, margin: float = 0.0):
    """Parameter count above which PyTorch stays faster than the tensor engine.

    "Faster" means by more than ``margin`` (0.1 = at least 10% less time).
    Interpolated in log-log space between the two measured sizes where the winner
    flips. ``None`` if PyTorch never takes over; ``0`` if it is faster everywhere.
    """
    t = {h: (p, us) for h, p, us in tensor}
    pts = [(p, us * (1 + margin), t[h][1]) for h, p, us in torch if h in t]
    faster = [torch_us < tensor_us for _, torch_us, tensor_us in pts]
    if not faster or not faster[-1]:
        return None
    first = len(faster)
    while first > 0 and faster[first - 1]:
        first -= 1
    if first == 0:
        return 0
    (p0, a0, b0), (p1, a1, b1) = pts[first - 1], pts[first]
    r0, r1 = math.log(a0 / b0), math.log(a1 / b1)  # log(torch / tensor): >0 then <0
    frac = r0 / (r0 - r1)
    return math.exp(math.log(p0) + frac * (math.log(p1) - math.log(p0)))


def footer(env) -> str:
    return (
        f"{env['cpu']}, {env['os'].split('-with')[0]} · Python {env['python']}, "
        f"NumPy {env['numpy']} ({env['numpy_blas']}), PyTorch {env['torch']} · float64, "
        f"median of {env['repeats']} timed runs · {env['date']}"
    )


def _style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_training(rows, env, path: Path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    series = training_series(rows)
    batches = sorted({k[0] for k in series})
    fig, axes = plt.subplots(1, len(batches), figsize=(4.2 * len(batches), 4.6), sharey=True)
    axes = list(axes) if len(batches) > 1 else [axes]
    for ax, batch in zip(axes, batches):
        _style(ax)
        ticks = {}
        for engine in ("scalar", "tensor", "torch"):
            for threads in ("1", "default"):
                pts = series.get((batch, engine, threads))
                if not pts:
                    continue
                ticks.update({p: h for h, p, _ in pts})
                ax.plot(
                    [p for _, p, _ in pts],
                    [us for _, _, us in pts],
                    STYLES[threads],
                    color=COLORS[engine],
                    linewidth=2,
                    marker="o",
                    markersize=5,
                    markeredgecolor="white",
                    markeredgewidth=1,
                )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(sorted(ticks))
        ax.set_xticklabels([f"{ticks[p]}\n{p:,}" for p in sorted(ticks)])
        ax.minorticks_off()
        ax.set_title(f"batch {batch}", color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("hidden width h  /  parameters", color=MUTED, fontsize=9)

        cross = crossover(
            series.get((batch, "tensor", "1"), []),
            series.get((batch, "torch", "1"), []),
            margin=MARGIN,
        )
        if cross:
            ax.axvline(cross, color=MUTED, linestyle=":", linewidth=1.2)
            ax.annotate(
                f"1 thread: PyTorch ≥{MARGIN:.0%}\nfaster above\n≈{_round(cross):,} params",
                xy=(cross, 0.6),
                xycoords=("data", "axes fraction"),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
                color=TEXT,
            )
        elif cross == 0:
            ax.text(0.03, 0.6, f"1 thread: PyTorch ≥{MARGIN:.0%}\nfaster at every size",
                    transform=ax.transAxes, va="center", fontsize=8.5, color=TEXT)

    axes[0].set_ylabel("time per training step (µs, log scale)", color=MUTED, fontsize=9)
    axes[0].yaxis.set_major_formatter(_us_formatter())
    handles = [
        Line2D([], [], color=COLORS[e], linewidth=2, marker="o", markersize=5, label=NAMES[e])
        for e in ("scalar", "tensor", "torch")
    ] + [
        Line2D([], [], color=MUTED, linestyle=STYLES["1"], linewidth=2, label="1 thread"),
        Line2D([], [], color=MUTED, linestyle=STYLES["default"], linewidth=2,
               label="default threads"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.995), labelcolor=TEXT)
    fig.suptitle(
        "One training step (forward + backward + SGD) of a 2 → h → h → 3 tanh MLP",
        x=0.01, y=1.07, ha="left", fontsize=12, color=TEXT,
    )
    fig.text(0.01, -0.04, footer(env), fontsize=7.5, color=MUTED, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_ops(rows, env, path: Path):
    import matplotlib.pyplot as plt

    ops = [("op_add", "a + b"), ("op_matmul", "a @ b (4×4)")]
    data = {(r["benchmark"], r["engine"]): r["median_us"] for r in rows if r["threads"] == "1"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharex=True)
    top = max(us for (bench, _), us in data.items() if bench in dict(ops))
    for ax, (op, label) in zip(axes, ops):
        _style(ax)
        ax.grid(True, axis="x", color=GRID)
        ax.grid(False, axis="y")
        engines = [e for e in ("python", "numpy", "scalar", "tensor", "torch") if (op, e) in data]
        values = [data[(op, e)] for e in engines]
        colors = [COLORS.get(e, BASELINE) for e in engines]
        y = range(len(engines))
        ax.barh(y, values, color=colors, height=0.6)
        ax.set_yticks(list(y))
        ax.set_yticklabels([NAMES[e] for e in engines])
        ax.invert_yaxis()
        for yi, v in zip(y, values):
            ax.text(v + top * 0.015, yi, f"{v:.2f} µs", va="center", fontsize=8.5, color=TEXT)
        ax.set_xlim(0, top * 1.25)
        ax.set_title(label, color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("time per operation, including recording it for backward (µs)",
                      color=MUTED, fontsize=9)
    fig.suptitle("Fixed cost of one tiny operation (one thread)", x=0.01, ha="left",
                 fontsize=12, color=TEXT)
    fig.text(0.01, -0.06, footer(env), fontsize=7.5, color=MUTED, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _round(x: float) -> int:
    digits = max(0, int(math.log10(x)) - 1)
    return int(round(x, -digits))


def _us_formatter():
    from matplotlib.ticker import FuncFormatter

    def fmt(v, _):
        if v >= 1_000_000:
            return f"{v / 1_000_000:g} s"
        if v >= 1000:
            return f"{v / 1000:g} ms"
        return f"{v:g} µs"

    return FuncFormatter(fmt)


def tables(rows) -> str:
    """Markdown tables of the medians, for the write-up."""
    out = ["| op | engine | 1 thread | default threads |", "|---|---|---:|---:|"]
    ops = {(r["benchmark"], r["engine"], r["threads"]): r["median_us"] for r in rows}
    for op in ("op_add", "op_matmul", "op_matmul_big"):
        for e in ("python", "numpy", "scalar", "tensor", "torch"):
            if (op, e, "1") in ops:
                d = ops.get((op, e, "default"))
                out.append(
                    f"| {op[3:]} | {NAMES[e]} | {_human(ops[(op, e, '1')])} | "
                    + (f"{_human(d)} |" if d is not None else "– |")
                )

    by_key = {(r["benchmark"], r["engine"], r["hidden"], r["batch"], r["threads"]): r
              for r in rows}
    phases = sorted({(k[2], k[3], k[1]) for k in by_key if k[0] == "phase_forward"})
    if phases:
        out += ["", "| h | batch | engine | zero_grad + forward | backward | optimizer |"
                " whole step |", "|---:|---:|---|---:|---:|---:|---:|"]
        for h, b, e in phases:
            parts = [by_key[(f"phase_{p}", e, h, b, "1")]["median_us"]
                     for p in ("forward", "backward", "optimizer", "total")]
            out.append(f"| {h} | {b} | {NAMES[e]} | " + " | ".join(map(_human, parts)) + " |")

    gc_rows = [r for r in rows if r["benchmark"] == "train_step_gc_off"]
    if gc_rows:
        out += ["", "| h | batch | scalar, GC on | per sample | scalar, GC off | per sample |",
                "|---:|---:|---:|---:|---:|---:|"]
        for r in sorted(gc_rows, key=lambda r: (r["hidden"], r["batch"])):
            on = by_key[("train_step_gc_on", "scalar", r["hidden"], r["batch"], "1")]["median_us"]
            off, b = r["median_us"], r["batch"]
            out.append(f"| {r['hidden']} | {b} | {_human(on)} | {_human(on / b)} | "
                       f"{_human(off)} | {_human(off / b)} |")

    out += ["", "| h | params | batch | scalar | tensor 1T | torch 1T | tensor def | torch def |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    steps = {
        (r["hidden"], r["batch"], r["engine"], r["threads"]): r
        for r in rows
        if r["benchmark"] == "train_step"
    }
    for h, b in sorted({(k[0], k[1]) for k in steps}):
        cells = []
        for e, t in [("scalar", "1"), ("tensor", "1"), ("torch", "1"),
                     ("tensor", "default"), ("torch", "default")]:
            r = steps.get((h, b, e, t))
            cells.append(_human(r["median_us"]) if r else "–")
        params = steps[(h, b, "tensor", "1")]["params"]
        out.append(f"| {h} | {params:,} | {b} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def _human(us: float) -> str:
    if us >= 1_000_000:
        return f"{us / 1_000_000:.2f} s"
    if us >= 1000:
        return f"{us / 1000:.2f} ms"
    if us >= 10:
        return f"{us:.0f} µs"
    return f"{us:.2f} µs"


def main(results_dir: Path = RESULTS_DIR, figures_dir: Path = FIGURES_DIR):
    import matplotlib

    matplotlib.use("Agg")
    rows, env = load(results_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_training(rows, env, figures_dir / "training_step.png")
    plot_ops(rows, env, figures_dir / "per_op.png")
    print(tables(rows))
    print(f"\ncharts written to {figures_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    main(args.results, args.figures)
