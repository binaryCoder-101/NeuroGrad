<script lang="ts">
  import BoundaryCanvas from "../components/BoundaryCanvas.svelte";
  import ConfigFields from "../components/ConfigFields.svelte";
  import HealthPanel from "../components/HealthPanel.svelte";
  import Icon from "../components/Icon.svelte";
  import LossChart, { type ChartLine } from "../components/LossChart.svelte";
  import NumpyGate from "../components/NumpyGate.svelte";
  import RunControls from "../components/RunControls.svelte";
  import Segmented from "../components/Segmented.svelte";
  import { asApiError, call, runtime } from "../lib/bridge.svelte";
  import { classColor } from "../lib/classes";
  import {
    LEARNING_RATES,
    LOSS_NAMES,
    OPTIMIZERS,
    RECOMMENDED_LR,
    classesOf,
    defaultConfig,
    fmtLoss,
    fmtNorm,
    fmtPercent,
    runKeys,
    runLoop,
    ui,
    type OptimizerName,
  } from "../lib/training";
  import type { ApiError, Boundary, Health, Metrics, Preset, TrainingConfig, TrainingSession } from "../lib/types";

  let config = $state<TrainingConfig>(defaultConfig());
  const classes = $derived(classesOf(config));

  function pickOptimizer(name: OptimizerName) {
    config.optimizer = name;
    config.lr = RECOMMENDED_LR[name];
  }

  // ---- "break it" presets and one-click fixes ---------------------------------------

  let presets = $state<Preset[]>([]);
  let startAfterCreate = false;

  const presetKey = (c: Partial<TrainingConfig>) => JSON.stringify({ ...defaultConfig(), ...c });
  const activePreset = $derived(presets.find((p) => presetKey(p.config) === JSON.stringify(config)) ?? null);

  /** Load a preset, paused: some problems are visible before the first step. */
  function loadPreset(p: Preset) {
    config = { ...defaultConfig(), ...p.config };
  }

  /** Apply a suggested fix to the current settings and train the fixed network. */
  function applyFix(changes: Partial<TrainingConfig>) {
    Object.assign(config, changes);
    startAfterCreate = true;
  }

  // ---- session state ----------------------------------------------------------------

  let session = $state.raw<TrainingSession | null>(null);
  let boundary = $state.raw<Boundary | null>(null);
  let health = $state.raw<Health | null>(null);
  let metrics = $state<Metrics | null>(null);
  let error = $state<ApiError | null>(null);
  let training = $state(false);
  let stepsPerSecond = $state(0);
  let logScale = $state(false);

  // History arrays are raw state: pushing to them isn't tracked (cheap for long runs),
  // `revision` tells the chart to redraw, and replacing them passes the new arrays down.
  let steps = $state.raw<number[]>([]);
  let losses = $state.raw<(number | null)[]>([]);
  let accuracies = $state.raw<(number | null)[]>([]);
  let revision = $state(0);
  const MAX_POINTS = 4000;

  const lines = $derived<ChartLine[]>([
    { label: "accuracy", color: "#10b981", axis: "acc", values: accuracies },
    { label: "loss", color: "#6366f1", axis: "loss", values: losses },
  ]);

  // Bumped whenever the session is replaced, so stale replies and loops stop.
  let generation = 0;

  function record(m: Metrics) {
    metrics = m;
    steps.push(m.step);
    losses.push(m.loss);
    accuracies.push(m.accuracy === null ? null : 100 * m.accuracy);
    if (steps.length > MAX_POINTS) {
      // Keep every other point: long runs stay cheap to draw and still span step 0 to now.
      steps = steps.filter((_, i) => i % 2 === 0);
      losses = losses.filter((_, i) => i % 2 === 0);
      accuracies = accuracies.filter((_, i) => i % 2 === 0);
    }
    revision++;
  }

  async function refreshBoundary(gen: number) {
    const b = await call<Boundary>("training_boundary", { resolution: 100 });
    if (gen === generation) boundary = b;
  }

  async function refreshHealth(gen: number) {
    const h = await call<Health>("training_health");
    if (gen === generation) health = h;
  }

  async function create() {
    const gen = ++generation;
    training = false;
    try {
      const s = await call<TrainingSession>("training_create", { config: $state.snapshot(config) });
      if (gen !== generation) return;
      session = s;
      error = null;
      steps = [];
      losses = [];
      accuracies = [];
      stepsPerSecond = 0;
      record(s.metrics);
      await Promise.all([refreshBoundary(gen), refreshHealth(gen)]);
      if (startAfterCreate && gen === generation) {
        startAfterCreate = false;
        training = true;
        loop();
      }
    } catch (err) {
      if (gen === generation) error = asApiError(err);
    }
  }

  // Once NumPy is in, fetch the presets, and (re)create the session whenever the
  // configuration changes.
  $effect(() => {
    if (runtime.numpy === "ready" && presets.length === 0) {
      call<Preset[]>("training_presets").then((p) => (presets = p));
    }
  });
  $effect(() => {
    if (runtime.numpy !== "ready") return;
    void JSON.stringify(config);
    const timer = setTimeout(create, 120);
    return () => clearTimeout(timer);
  });

  // ---- running ----------------------------------------------------------------------

  async function loop() {
    const gen = generation;
    try {
      await runLoop({
        alive: () => training && gen === generation,
        step: async (n) => {
          const before = metrics?.step ?? 0;
          const m = await call<Metrics>("training_step", { n_steps: n });
          if (gen !== generation) return { advanced: 0, stop: true };
          record(m);
          if (m.diverged) training = false;
          return { advanced: m.step - before, stop: m.diverged };
        },
        every: [
          { ms: 120, run: () => refreshBoundary(gen) },
          { ms: 400, run: () => refreshHealth(gen) },
        ],
        onRate: (r) => (stepsPerSecond = r),
      });
    } catch (err) {
      if (gen === generation) error = asApiError(err);
      training = false;
    }
    if (gen === generation) await Promise.all([refreshBoundary(gen), refreshHealth(gen)]).catch(() => {});
  }

  function toggleTraining() {
    if (!session || metrics?.diverged) return;
    training = !training;
    if (training) loop();
  }

  async function stepOnce() {
    if (!session || metrics?.diverged) return;
    training = false;
    const gen = generation;
    try {
      const m = await call<Metrics>("training_step", { n_steps: 1 });
      if (gen !== generation) return;
      record(m);
      await Promise.all([refreshBoundary(gen), refreshHealth(gen)]);
    } catch (err) {
      error = asApiError(err);
    }
  }

  const onkeydown = runKeys(toggleTraining, stepOnce);

  $effect(() => () => {
    generation++; // leaving the mode stops the loop
  });
</script>

<svelte:window {onkeydown} />

<NumpyGate>
  <div class="grid grid-cols-1 lg:h-full lg:min-h-0 lg:grid-cols-[320px_minmax(0,1fr)]">
    <!-- Left: presets and configuration. Every change starts a fresh network. -->
    <aside class="flex flex-col gap-6 border-b border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-5 lg:min-h-0 lg:overflow-y-auto lg:border-r lg:border-b-0">
      <section>
        <h2 class={ui.groupTitle}>Break it</h2>
        <div class="grid grid-cols-2 gap-1.5">
          {#each presets as p (p.id)}
            <button
              type="button"
              onclick={() => loadPreset(p)}
              title={p.description}
              aria-pressed={activePreset?.id === p.id}
              class="rounded-lg border px-2.5 py-1.5 text-left text-xs font-medium transition {activePreset?.id === p.id
                ? 'border-indigo-300 dark:border-indigo-700 bg-indigo-50 dark:bg-indigo-950/60 text-slate-900 dark:text-slate-100'
                : 'border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-600 hover:bg-slate-50 dark:hover:bg-slate-950'}"
            >
              {p.name}
            </button>
          {/each}
        </div>
        <p class="mt-2 {ui.note}">
          {activePreset?.description ?? "Presets that make training fail in a specific way. Pick one, look at the gradient health panel, then press Train."}
        </p>
      </section>

      <ConfigFields bind:config nParams={session?.n_params ?? null}>
        {#snippet optimizer()}
          <div>
            <span class={ui.heading}>Optimizer</span>
            <Segmented label="Optimizer" value={config.optimizer} onchange={pickOptimizer} options={OPTIMIZERS} />
          </div>
          <div>
            <label for="lr" class={ui.heading}>Learning rate</label>
            <select id="lr" class="{ui.field} font-mono" value={config.lr} onchange={(e) => (config.lr = Number(e.currentTarget.value))}>
              {#each LEARNING_RATES as lr (lr)}
                <option value={lr}>{lr}{lr === RECOMMENDED_LR[config.optimizer] ? " (suggested)" : ""}</option>
              {/each}
            </select>
          </div>
        {/snippet}
      </ConfigFields>
    </aside>

    <!-- Right: controls, then the boundary, the curves and gradient health. -->
    <section class="flex flex-col lg:min-h-0">
      <RunControls running={training} disabled={!session || !!metrics?.diverged} verb="Train" ontoggle={toggleTraining} onstep={stepOnce} onreset={create}>
        <div><dt class={ui.statLabel}>Step</dt><dd class="font-mono tabular-nums">{metrics?.step.toLocaleString() ?? "—"}</dd></div>
        <div><dt class={ui.statLabel}>Loss</dt><dd class="font-mono tabular-nums text-indigo-600 dark:text-indigo-400">{fmtLoss(metrics?.loss)}</dd></div>
        <div><dt class={ui.statLabel}>Accuracy</dt><dd class="font-mono tabular-nums text-emerald-600 dark:text-emerald-400">{fmtPercent(metrics?.accuracy)}</dd></div>
        <div><dt class={ui.statLabel} title="Gradient norm before clipping, at the last step">Grad norm</dt><dd class="font-mono tabular-nums">{fmtNorm(metrics?.grad_norm)}</dd></div>
        <div><dt class={ui.statLabel}>Steps / s</dt><dd class="font-mono tabular-nums">{training && stepsPerSecond ? Math.round(stepsPerSecond).toLocaleString() : "—"}</dd></div>
      </RunControls>

      {#if error}
        <div class="flex items-start gap-2 border-b border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/50 px-5 py-2.5 text-sm text-rose-800 dark:text-rose-300" role="alert">
          <Icon name="alert" /> {error.message}
        </div>
      {:else if metrics?.diverged}
        <div class="flex items-start gap-2 border-b border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/50 px-5 py-2.5 text-sm text-rose-800 dark:text-rose-300" role="alert">
          <Icon name="alert" />
          <span><span class="font-medium">Training diverged:</span> the loss stopped being a finite number. See the gradient health panel for a fix.</span>
        </div>
      {/if}

      <div class="grid flex-1 grid-cols-1 gap-px bg-slate-200 dark:bg-slate-800 lg:min-h-0 lg:overflow-y-auto xl:grid-cols-2 xl:overflow-visible">
        <div class="flex min-h-0 flex-col bg-white dark:bg-slate-900 p-5">
          <div class="mb-3 flex flex-wrap items-baseline justify-between gap-2">
            <h2 class={ui.panelTitle}>Decision boundary</h2>
            <div class="flex items-center gap-3 text-xs text-slate-500 dark:text-slate-400">
              {#each Array.from({ length: classes }, (_, k) => k) as k (k)}
                <span class="inline-flex items-center gap-1"><span class="h-2.5 w-2.5 rounded-full" style:background={classColor(k)}></span>class {k}</span>
              {/each}
            </div>
          </div>
          <div class="aspect-square w-full xl:aspect-auto xl:min-h-0 xl:flex-1">
            {#if session}
              <BoundaryCanvas {boundary} points={session.points} labels={session.labels} extent={session.extent} />
            {/if}
          </div>
          <p class="mt-3 {ui.note}">
            The background is the network's prediction for every point in the plane. Stronger colour means a more confident prediction.
          </p>
        </div>

        <div class="flex min-h-0 flex-col bg-white dark:bg-slate-900">
          <div class="flex flex-col p-5 pb-3">
            <div class="mb-2 flex flex-wrap items-center justify-between gap-2">
              <h2 class={ui.panelTitle}>Loss and accuracy</h2>
              <div class="flex items-center gap-3 text-xs text-slate-500 dark:text-slate-400">
                <span class="inline-flex items-center gap-1"><span class="h-0.5 w-3 rounded bg-indigo-500"></span>{LOSS_NAMES[config.loss]}</span>
                <span class="inline-flex items-center gap-1"><span class="h-0.5 w-3 rounded bg-emerald-500"></span>accuracy</span>
                <label class="inline-flex items-center gap-1"><input type="checkbox" class="accent-indigo-600" bind:checked={logScale} />log</label>
              </div>
            </div>
            <div class="h-56">
              <LossChart {steps} {lines} {revision} log={logScale} />
            </div>
            <p class="mt-2 {ui.note}">
              {#if config.loss === "cross_entropy"}
                Cross-entropy is the loss language models are trained with: −log of the probability given to the right answer. Random guessing scores log {classes} ≈ {Math.log(classes).toFixed(3)}.
              {:else if config.loss === "bce"}
                Binary cross-entropy: one output, squashed by a sigmoid into the probability of class 1. Random guessing scores log 2 ≈ 0.693.
              {:else}
                Hinge loss only cares about the sign of the output and a margin of 1, so it reaches exactly 0 once every point is classified with room to spare.
              {/if}
            </p>
          </div>
          <div class="border-t border-slate-200 dark:border-slate-800 p-5 pt-4 xl:min-h-0 xl:flex-1 xl:overflow-y-auto">
            <h2 class="{ui.panelTitle} mb-3">Gradient health</h2>
            <HealthPanel {health} onfix={applyFix} />
          </div>
        </div>
      </div>
    </section>
  </div>
</NumpyGate>
