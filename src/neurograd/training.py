"""Training sessions for the playground: a dataset, a tensor MLP and an optimizer.

Everything is driven by a plain-dict config, so a session can be created from
JSON (the browser) or from a REPL. :mod:`neurograd.web_api` wraps this module.
"""

from __future__ import annotations

import base64
import math
from dataclasses import asdict, dataclass, field, fields

import numpy as np

from neurograd import data as datasets
from neurograd.diagnostics import layer_stats, snapshot, warnings
from neurograd.errors import ConfigError
from neurograd.optim import SGD, Adam
from neurograd.tensor import Tensor, no_grad
from neurograd.tensor import functional as F
from neurograd.tensor.nn import ACTIVATIONS, INITS, MLP

DATASETS = ("moons", "circles", "xor", "spiral")
LOSSES = ("cross_entropy", "bce", "hinge")
OPTIMIZERS = ("sgd", "momentum", "adam")
MOMENTUM = 0.9

# A diverging run is an expected outcome here (it's reported as "diverged"), so
# NumPy's overflow warnings would only be noise.
_quiet = np.errstate(over="ignore", invalid="ignore", divide="ignore")


@dataclass
class TrainingConfig:
    dataset: str = "spiral"
    n_classes: int = 3  # used by "spiral"; the other datasets always have 2
    n_samples: int = 300
    noise: float = 0.05
    hidden: list[int] = field(default_factory=lambda: [16, 16])
    activation: str = "tanh"
    init: str = "default"
    loss: str = "cross_entropy"
    optimizer: str = "adam"
    lr: float = 0.01
    batch_size: int | None = None  # None: the whole dataset every step
    clip: float | None = None  # None: no gradient clipping
    seed: int = 0

    @classmethod
    def from_dict(cls, raw: dict | None) -> TrainingConfig:
        raw = dict(raw or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ConfigError(f"unknown config option(s): {', '.join(unknown)}")
        try:
            cfg = cls(**raw)
            cfg.n_classes = int(cfg.n_classes)
            cfg.n_samples = int(cfg.n_samples)
            cfg.noise = float(cfg.noise)
            cfg.hidden = [int(h) for h in cfg.hidden]
            cfg.lr = float(cfg.lr)
            cfg.batch_size = None if not cfg.batch_size else int(cfg.batch_size)
            cfg.clip = None if cfg.clip in (None, 0) else float(cfg.clip)
            cfg.seed = int(cfg.seed)
        except (TypeError, ValueError) as e:
            raise ConfigError(f"invalid config: {e}") from None
        cfg._validate()
        return cfg

    @property
    def classes(self) -> int:
        return self.n_classes if self.dataset == "spiral" else 2

    def _validate(self):
        def choice(name, options):
            if getattr(self, name) not in options:
                raise ConfigError(f"{name} must be one of {', '.join(options)}")

        choice("dataset", DATASETS)
        choice("activation", ACTIVATIONS)
        choice("init", INITS)
        choice("loss", LOSSES)
        choice("optimizer", OPTIMIZERS)
        if not 2 <= self.n_classes <= 5:
            raise ConfigError("n_classes must be between 2 and 5")
        if not 20 <= self.n_samples <= 1000:
            raise ConfigError("n_samples must be between 20 and 1000")
        if not 0 <= self.noise <= 1:
            raise ConfigError("noise must be between 0 and 1")
        if not 1 <= len(self.hidden) <= 6 or not all(1 <= h <= 128 for h in self.hidden):
            raise ConfigError("hidden needs 1 to 6 layers of 1 to 128 units, e.g. [16, 16]")
        if not (math.isfinite(self.lr) and 0 < self.lr <= 10):
            raise ConfigError("lr must be greater than 0 and at most 10")
        if self.batch_size is not None and self.batch_size < 1:
            raise ConfigError("batch_size must be at least 1")
        if self.clip is not None and not (math.isfinite(self.clip) and self.clip > 0):
            raise ConfigError("clip must be a positive number")
        if self.loss != "cross_entropy" and self.classes != 2:
            raise ConfigError(
                f"{self.loss} loss only works with 2 classes; use cross_entropy for {self.classes}"
            )


def make_dataset(cfg: TrainingConfig) -> tuple[np.ndarray, np.ndarray]:
    kwargs = dict(n=cfg.n_samples, noise=cfg.noise, seed=cfg.seed)
    if cfg.dataset == "spiral":
        X, y = datasets.make_spiral(n_classes=cfg.n_classes, **kwargs)
    else:
        X, y = getattr(datasets, f"make_{cfg.dataset}")(**kwargs)
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64)


def _extent(X: np.ndarray) -> list[float]:
    """A square region around the data with some margin: [xmin, xmax, ymin, ymax]."""
    lo, hi = X.min(axis=0), X.max(axis=0)
    center = (lo + hi) / 2
    half = max(hi - lo) / 2 * 1.15 + 0.1
    return [
        float(center[0] - half),
        float(center[0] + half),
        float(center[1] - half),
        float(center[1] + half),
    ]


def _number(x: float) -> float | None:
    """JSON-safe float: None for NaN and infinity."""
    x = float(x)
    return x if math.isfinite(x) else None


class TrainingRun:
    """One model training on one dataset.

    Args:
        cfg: the configuration.
        data: ``(X, y)`` to train on; built from ``cfg`` when omitted, so that several
            runs (the optimizer race) can share one dataset.
    """

    def __init__(self, cfg: TrainingConfig, data: tuple[np.ndarray, np.ndarray] | None = None):
        self.cfg = cfg
        self.X, self.y = data if data is not None else make_dataset(cfg)
        self.classes = cfg.classes
        outputs = self.classes if cfg.loss == "cross_entropy" else 1
        self.model = MLP(2, [*cfg.hidden, outputs], cfg.activation, cfg.init, seed=cfg.seed)
        self.params = self.model.parameters()
        if cfg.optimizer == "adam":
            self.opt = Adam(self.params, lr=cfg.lr)
        else:
            momentum = MOMENTUM if cfg.optimizer == "momentum" else 0.0
            self.opt = SGD(self.params, lr=cfg.lr, momentum=momentum)
        # Batches are drawn from their own generator, seeded the same way for every
        # run of a config, so runs that differ only in optimizer see identical batches.
        self.batch_rng = np.random.default_rng(cfg.seed + 1)
        self.step_count = 0
        self.grad_norm: float | None = None
        self.diverged = False
        self._before: list[np.ndarray] | None = None
        self.extent = _extent(self.X)

    @property
    def n_params(self) -> int:
        return sum(p.size for p in self.params)

    # ---- the loss, in the three flavours --------------------------------------------

    def _loss(self, out: Tensor, y: np.ndarray) -> Tensor:
        if self.cfg.loss == "cross_entropy":
            return F.cross_entropy(out, y)
        scores = out.reshape(-1)
        if self.cfg.loss == "bce":
            return F.binary_cross_entropy_with_logits(scores, y.astype(np.float64))
        return F.hinge(scores, 2.0 * y - 1.0)

    def _predict(self, out: np.ndarray) -> np.ndarray:
        if self.cfg.loss == "cross_entropy":
            return out.argmax(axis=1)
        return (out[:, 0] > 0).astype(np.int64)

    @_quiet
    def probabilities(self, X: np.ndarray) -> np.ndarray:
        """``(N, classes)`` class probabilities. For hinge loss (which has no probabilities)
        the score is squashed with ``sigmoid(2 * score)``, for display only."""
        with no_grad():
            out = self.model(X).data
        if self.cfg.loss == "cross_entropy":
            shifted = out - out.max(axis=1, keepdims=True)
            e = np.exp(shifted)
            p = e / e.sum(axis=1, keepdims=True)
        else:
            z = out[:, 0] * (2.0 if self.cfg.loss == "hinge" else 1.0)
            p1 = np.exp(-np.logaddexp(0.0, -z))
            p = np.stack([1 - p1, p1], axis=1)
        return np.nan_to_num(p, nan=1.0 / self.classes)

    # ---- training -------------------------------------------------------------------

    def _batch(self) -> np.ndarray | None:
        size = self.cfg.batch_size
        if size is None or size >= len(self.X):
            return None
        return self.batch_rng.choice(len(self.X), size=size, replace=False)

    @_quiet
    def step(self, n_steps: int = 1):
        """Run ``n_steps`` optimizer steps. Stops early if the loss stops being finite."""
        for i in range(n_steps):
            if self.diverged:
                return
            idx = self._batch()
            X, y = (self.X, self.y) if idx is None else (self.X[idx], self.y[idx])
            loss = self._loss(self.model(X), y)
            if not math.isfinite(loss.item()):
                self.diverged = True
                return
            self.opt.zero_grad()
            loss.backward()
            norm = math.sqrt(sum(float((p.grad**2).sum()) for p in self.params))
            self.grad_norm = norm
            if self.cfg.clip is not None and norm > self.cfg.clip:
                scale = self.cfg.clip / (norm + 1e-6)
                for p in self.params:
                    p.grad = p.grad * scale
            if i == n_steps - 1:
                self._before = snapshot(self.model)
            self.opt.step()
            self.step_count += 1
            if not all(np.isfinite(p.data).all() for p in self.params):
                self.diverged = True

    @_quiet
    def evaluate(self) -> tuple[float, float]:
        """Loss and accuracy on the whole dataset, without building a graph."""
        with no_grad():
            out = self.model(self.X)
            loss = self._loss(out, self.y).item()
        accuracy = float(np.mean(self._predict(out.data) == self.y))
        return loss, accuracy

    def metrics(self) -> dict:
        loss, accuracy = self.evaluate()
        diverged = self.diverged or not math.isfinite(loss)
        return {
            "step": self.step_count,
            "loss": _number(loss),
            "accuracy": accuracy if not diverged else None,
            "grad_norm": None if self.grad_norm is None else _number(self.grad_norm),
            "diverged": diverged,
        }

    def boundary(self, resolution: int = 100) -> dict:
        """Class probabilities on a ``resolution`` × ``resolution`` grid over :attr:`extent`.

        ``probs`` is base64-encoded bytes, one byte per probability (``round(p * 255)``),
        ``classes`` bytes per cell, row-major. Rows run from the top of the plot
        (largest y) down; columns from left (smallest x) to right. Bytes instead of
        JSON numbers make a 100 × 100 grid about 5× smaller, which matters because
        the page asks for it several times a second while training.
        """
        resolution = int(resolution)
        if not 4 <= resolution <= 200:
            raise ConfigError("resolution must be between 4 and 200")
        x0, x1, y0, y1 = self.extent
        xs = np.linspace(x0, x1, resolution)
        ys = np.linspace(y1, y0, resolution)
        gx, gy = np.meshgrid(xs, ys)
        grid = np.column_stack([gx.ravel(), gy.ravel()])
        probs = self.probabilities(grid)
        return {
            "resolution": resolution,
            "classes": self.classes,
            "extent": self.extent,
            "probs": base64.b64encode(np.round(probs * 255).astype(np.uint8).tobytes()).decode(),
        }

    @_quiet
    def health(self) -> dict:
        """Per-layer statistics and warnings, measured on the whole dataset.

        Runs one forward and backward pass over all the data (without updating the
        weights), so the numbers describe the model as it is now.
        """
        loss = None
        if not self.diverged:
            saved = [p.grad for p in self.params]
            self.opt.zero_grad()
            out = self._loss(self.model(self.X), self.y)
            out.backward()
            loss = out.item()
        stats = layer_stats(self.model, self._before)
        if not self.diverged:
            for p, g in zip(self.params, saved):
                p.grad = g
        return {
            "step": self.step_count,
            "layers": stats,
            "warnings": warnings(stats, loss if loss is not None and math.isfinite(loss) else None),
        }

    def describe(self) -> dict:
        return {
            "config": asdict(self.cfg),
            "n_params": self.n_params,
            "classes": self.classes,
            "points": np.round(self.X, 4).tolist(),
            "labels": self.y.tolist(),
            "extent": self.extent,
        }


DEFAULT_RACE = [
    {"optimizer": "sgd", "lr": 0.1},
    {"optimizer": "momentum", "lr": 0.1},
    {"optimizer": "adam", "lr": 0.01},
]


class Race:
    """Several optimizers training identical copies of one model on the same data."""

    def __init__(self, raw: dict | None):
        raw = dict(raw or {})
        entries = raw.pop("optimizers", None) or DEFAULT_RACE
        if not 1 <= len(entries) <= 4:
            raise ConfigError("a race needs 1 to 4 optimizers")
        base = TrainingConfig.from_dict(raw)
        data = make_dataset(base)
        self.runs = []
        for entry in entries:
            entry = dict(entry)
            label = entry.pop("label", None)
            cfg = TrainingConfig.from_dict({**asdict(base), **entry})
            run = TrainingRun(cfg, data)
            run.label = label or f"{cfg.optimizer} (lr {cfg.lr:g})"
            self.runs.append(run)

    def step(self, n_steps: int = 1):
        for run in self.runs:
            run.step(n_steps)

    def metrics(self) -> list[dict]:
        return [
            {"label": r.label, "optimizer": r.cfg.optimizer, "lr": r.cfg.lr, **r.metrics()}
            for r in self.runs
        ]

    def describe(self) -> dict:
        first = self.runs[0].describe()
        return {
            **{k: first[k] for k in ("n_params", "classes", "points", "labels", "extent")},
            "runs": [{"label": r.label, "config": asdict(r.cfg)} for r in self.runs],
        }
