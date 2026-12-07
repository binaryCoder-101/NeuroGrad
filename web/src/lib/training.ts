// Shared by Training mode and the optimizer race: option lists, defaults, the
// adaptive training loop, and formatting.

import type { TrainingConfig } from "./types";

export const DATASETS = [
  { id: "spiral3", label: "Spiral · 3 classes", dataset: "spiral", n_classes: 3 },
  { id: "spiral2", label: "Spiral · 2 classes", dataset: "spiral", n_classes: 2 },
  { id: "moons", label: "Moons", dataset: "moons", n_classes: 2 },
  { id: "circles", label: "Circles", dataset: "circles", n_classes: 2 },
  { id: "xor", label: "XOR", dataset: "xor", n_classes: 2 },
] as const;

export const INITS = [
  { value: "default", label: "Default (PyTorch)" },
  { value: "xavier", label: "Xavier (for tanh)" },
  { value: "he", label: "He (for ReLU)" },
  { value: "too_small", label: "Too small (broken)" },
  { value: "too_large", label: "Too large (broken)" },
] as const;

export type OptimizerName = TrainingConfig["optimizer"];

export const OPTIMIZERS: { value: OptimizerName; label: string; color: string }[] = [
  { value: "sgd", label: "SGD", color: "#f43f5e" }, // rose-500
  { value: "momentum", label: "Momentum", color: "#0ea5e9" }, // sky-500
  { value: "adam", label: "Adam", color: "#8b5cf6" }, // violet-500
];

export const LEARNING_RATES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3];
/** Also the optimizer race's starting learning rates (see neurograd/training.py DEFAULT_RACE). */
export const RECOMMENDED_LR: Record<OptimizerName, number> = { sgd: 0.3, momentum: 0.1, adam: 0.01 };
export const BATCH_SIZES = [null, 8, 16, 32, 64, 128];
export const MAX_HIDDEN_LAYERS = 8;

export const LOSS_NAMES = { cross_entropy: "Cross-entropy", bce: "Binary cross-entropy", hinge: "Hinge" } as const;

export function defaultConfig(): TrainingConfig {
  return {
    dataset: "spiral",
    n_classes: 3,
    n_samples: 300,
    noise: 0.05,
    hidden: [16, 16],
    activation: "tanh",
    init: "default",
    loss: "cross_entropy",
    optimizer: "adam",
    lr: 0.01,
    batch_size: null,
    clip: null,
    seed: 0,
  };
}

export const classesOf = (c: TrainingConfig) => (c.dataset === "spiral" ? c.n_classes : 2);

export const fmtLoss = (v: number | null | undefined) =>
  v == null ? "—" : v === 0 ? "0" : v < 0.001 ? v.toExponential(1) : v.toFixed(3);
export const fmtNorm = (v: number | null | undefined) =>
  v == null ? "—" : v === 0 ? "0" : v >= 100 || v < 0.01 ? v.toExponential(1) : v.toFixed(2);
export const fmtPercent = (v: number | null | undefined) => (v == null ? "—" : `${(100 * v).toFixed(1)}%`);

// ---- the training loop ----------------------------------------------------------------

const nextFrame = () => new Promise((resolve) => requestAnimationFrame(resolve));

export interface LoopHooks {
  /** Checked before every call; return false to stop. */
  alive: () => boolean;
  /** Run `n` steps in the worker; report how many steps were taken and whether to stop. */
  step: (n: number) => Promise<{ advanced: number; stop: boolean }>;
  /** Refreshes to run at most every `ms` milliseconds (and once more when stopping). */
  every: { ms: number; run: () => Promise<unknown> }[];
  onRate: (stepsPerSecond: number) => void;
}

const TARGET_MS = 30; // per worker call: long enough to be efficient, short enough to stay smooth

/**
 * Train until `alive()` turns false. The number of steps per worker call adapts so
 * each call takes about 30 ms, and the page gets a frame between calls, so it never
 * freezes however fast or slow the model is.
 */
export async function runLoop(h: LoopHooks) {
  let batch = 5;
  const last = h.every.map(() => 0);
  let windowStart = performance.now();
  let windowSteps = 0;
  try {
    while (h.alive()) {
      const t0 = performance.now();
      const { advanced, stop } = await h.step(batch);
      if (!h.alive()) return;
      const elapsed = performance.now() - t0;
      batch = Math.max(1, Math.min(500, Math.round(batch * Math.min(2, TARGET_MS / Math.max(elapsed, 1)))));
      windowSteps += advanced;

      for (let i = 0; i < h.every.length; i++) {
        if (stop || performance.now() - last[i] > h.every[i].ms) {
          await h.every[i].run();
          last[i] = performance.now();
        }
      }
      const now = performance.now();
      if (now - windowStart > 500) {
        h.onRate((1000 * windowSteps) / (now - windowStart));
        windowStart = now;
        windowSteps = 0;
      }
      if (stop) return;
      await nextFrame();
    }
  } finally {
    h.onRate(0);
  }
}

/** Space toggles, → steps; ignored while typing in a field. */
export function runKeys(toggle: () => void, step: () => void) {
  return (event: KeyboardEvent) => {
    const target = event.target as HTMLElement;
    if (target.closest("input, textarea, select, [contenteditable]")) return;
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key === " ") {
      event.preventDefault();
      toggle();
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      step();
    }
  };
}

// ---- shared class strings -------------------------------------------------------------

const base =
  "inline-flex h-9 items-center justify-center gap-1.5 rounded-lg border px-3 text-sm font-medium shadow-sm transition disabled:cursor-not-allowed disabled:opacity-40";
export const ui = {
  button: `${base} border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-600 hover:text-slate-900 dark:hover:text-slate-100`,
  primary: `${base} border-indigo-600 bg-indigo-600 text-white hover:border-indigo-700 hover:bg-indigo-700`,
  field:
    "w-full rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2 py-1 text-sm outline-none focus:bg-white dark:focus:bg-slate-900 focus:ring-2 focus:ring-indigo-200 dark:focus:ring-indigo-800",
  heading: "mb-1.5 flex items-baseline justify-between text-xs font-medium text-slate-700 dark:text-slate-300",
  groupTitle: "mb-3 text-[11px] font-semibold uppercase tracking-wider text-slate-400 dark:text-slate-500",
  statLabel: "text-[11px] font-medium uppercase tracking-wider text-slate-400 dark:text-slate-500",
  panelTitle: "text-sm font-semibold text-slate-900 dark:text-slate-100",
  note: "text-xs text-slate-500 dark:text-slate-400",
};
