<script lang="ts">
  import BoundaryCanvas from "../components/BoundaryCanvas.svelte";
  import ConfigFields from "../components/ConfigFields.svelte";
  import Icon from "../components/Icon.svelte";
  import LossChart, { type ChartLine } from "../components/LossChart.svelte";
  import NumpyGate from "../components/NumpyGate.svelte";
  import RunControls from "../components/RunControls.svelte";
  import { asApiError, call, runtime } from "../lib/bridge.svelte";
  import {
    LEARNING_RATES,
    LOSS_NAMES,
    OPTIMIZERS,
    RECOMMENDED_LR,
    defaultConfig,
    fmtLoss,
    fmtPercent,
    runKeys,
    runLoop,
    ui,
    type OptimizerName,
  } from "../lib/training";
  import type { ApiError, Boundary, RaceMetrics, RaceSession, TrainingConfig } from "../lib/types";

  const TARGET = 0.95; // accuracy that counts as "finished"

  let config = $state<TrainingConfig>(defaultConfig());
  let rates = $state<Record<OptimizerName, number>>({ ...RECOMMENDED_LR });

  let session = $state.raw<RaceSession | null>(null);
  let boundaries = $state.raw<Boundary[]>([]);
  let metrics = $state.raw<RaceMetrics[]>([]);
  let reachedAt = $state<(number | null)[]>([null, null, null]);
  let error = $state<ApiError | null>(null);
  let racing = $state(false);
  let stepsPerSecond = $state(0);
  let logScale = $state(true);

  // Shared history: one x axis, one loss series per optimizer.
  let steps = $state.raw<number[]>([]);
  let series = $state.raw<(number | null)[][]>([[], [], []]);
  let revision = $state(0);
  const MAX_POINTS = 3000;

  const lines = $derived<ChartLine[]>(
    OPTIMIZERS.map((o, i) => ({ label: o.label, color: o.color, axis: "loss", values: series[i] })),
  );
  const step = $derived(Math.max(0, ...metrics.map((m) => m.step)));
  const finished = $derived(
    OPTIMIZERS.map((o, i) => ({ ...o, at: reachedAt[i] }))
      .filter((r) => r.at !== null)
      .sort((a, b) => a.at! - b.at!),
  );

  let generation = 0;

  function record(runs: RaceMetrics[]) {
    metrics = runs;
    steps.push(Math.max(...runs.map((r) => r.step)));
    runs.forEach((r, i) => {
      series[i].push(r.diverged ? null : r.loss);
      if (reachedAt[i] === null && (r.accuracy ?? 0) >= TARGET) reachedAt[i] = r.step;
    });
    if (steps.length > MAX_POINTS) {
      steps = steps.filter((_, i) => i % 2 === 0);
      series = series.map((s) => s.filter((_, i) => i % 2 === 0));
    }
    revision++;
  }

  async function refreshBoundaries(gen: number) {
    const r = await call<{ boundaries: Boundary[] }>("race_boundary", { resolution: 60 });
    if (gen === generation) boundaries = r.boundaries;
  }

  async function create() {
    const gen = ++generation;
    racing = false;
    try {
      const s = await call<RaceSession>("race_create", {
        config: {
          ...$state.snapshot(config),
          optimizers: OPTIMIZERS.map((o) => ({ optimizer: o.value, lr: rates[o.value] })),
        },
      });
      if (gen !== generation) return;
      session = s;
      error = null;
      steps = [];
      series = [[], [], []];
      reachedAt = [null, null, null];
      stepsPerSecond = 0;
      record(s.metrics);
      await refreshBoundaries(gen);
    } catch (err) {
      if (gen === generation) error = asApiError(err);
    }
  }

  $effect(() => {
    if (runtime.numpy !== "ready") return;
    void JSON.stringify(config);
    void JSON.stringify(rates);
    const timer = setTimeout(create, 120);
    return () => clearTimeout(timer);
  });

  const allDiverged = $derived(metrics.length > 0 && metrics.every((m) => m.diverged));

  async function loop() {
    const gen = generation;
    try {
      await runLoop({
        alive: () => racing && gen === generation,
        step: async (n) => {
          const before = step;
          const r = await call<{ runs: RaceMetrics[] }>("race_step", { n_steps: n });
          if (gen !== generation) return { advanced: 0, stop: true };
          record(r.runs);
          const stop = r.runs.every((m) => m.diverged);
          if (stop) racing = false;
          return { advanced: Math.max(...r.runs.map((m) => m.step)) - before, stop };
        },
        every: [{ ms: 200, run: () => refreshBoundaries(gen) }],
        onRate: (r) => (stepsPerSecond = r),
      });
    } catch (err) {
      if (gen === generation) error = asApiError(err);
      racing = false;
    }
    if (gen === generation) await refreshBoundaries(gen).catch(() => {});
  }

  function toggle() {
    if (!session || allDiverged) return;
    racing = !racing;
    if (racing) loop();
  }

  async function stepOnce() {
    if (!session || allDiverged) return;
    racing = false;
    const gen = generation;
    try {
      const r = await call<{ runs: RaceMetrics[] }>("race_step", { n_steps: 1 });
      if (gen !== generation) return;
      record(r.runs);
      await refreshBoundaries(gen);
    } catch (err) {
      error = asApiError(err);
    }
  }

  const onkeydown = runKeys(toggle, stepOnce);

  $effect(() => () => {
    generation++;
  });
</script>

<svelte:window {onkeydown} />

<NumpyGate>
  <div class="grid grid-cols-1 lg:h-full lg:min-h-0 lg:grid-cols-[320px_minmax(0,1fr)]">
    <aside class="flex flex-col gap-6 border-b border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-5 lg:min-h-0 lg:overflow-y-auto lg:border-r lg:border-b-0">
      <p class="text-sm text-slate-600 dark:text-slate-400">
        Three copies of the same network, with the same starting weights, see the same data in the same order.
        Only the optimizer differs.
      </p>
      <ConfigFields bind:config nParams={session?.n_params ?? null}>
        {#snippet optimizer()}
          <div>
            <span class={ui.heading}>Learning rates</span>
            <div class="flex flex-col gap-1.5">
              {#each OPTIMIZERS as o (o.value)}
                <div class="flex items-center gap-2">
                  <span class="h-2.5 w-2.5 shrink-0 rounded-full" style:background={o.color}></span>
                  <label for="lr-{o.value}" class="w-20 text-xs text-slate-700 dark:text-slate-300">{o.label}</label>
                  <select id="lr-{o.value}" class="{ui.field} font-mono" value={rates[o.value]} onchange={(e) => (rates[o.value] = Number(e.currentTarget.value))}>
                    {#each LEARNING_RATES as lr (lr)}
                      <option value={lr}>{lr}{lr === RECOMMENDED_LR[o.value] ? " (suggested)" : ""}</option>
                    {/each}
                  </select>
                </div>
              {/each}
            </div>
            <p class="mt-1.5 {ui.note}">Each starts at the rate Training mode suggests for it. Tune them to give SGD a fair chance.</p>
          </div>
        {/snippet}
      </ConfigFields>
    </aside>

    <section class="flex flex-col lg:min-h-0">
      <RunControls running={racing} disabled={!session || allDiverged} verb="Race" ontoggle={toggle} onstep={stepOnce} onreset={create}>
        <div><dt class={ui.statLabel}>Step</dt><dd class="font-mono tabular-nums">{step.toLocaleString()}</dd></div>
        <div><dt class={ui.statLabel}>Steps / s</dt><dd class="font-mono tabular-nums">{racing && stepsPerSecond ? Math.round(stepsPerSecond).toLocaleString() : "—"}</dd></div>
        <div>
          <dt class={ui.statLabel}>First to {Math.round(TARGET * 100)}%</dt>
          <dd class="flex items-center gap-1.5">
            {#if finished.length === 0}
              <span class="text-slate-400 dark:text-slate-500">—</span>
            {:else}
              {#each finished as f, i (f.value)}
                {#if i > 0}<span class="text-slate-300 dark:text-slate-600">·</span>{/if}
                <span class="inline-flex items-center gap-1 font-medium"><span class="h-2 w-2 rounded-full" style:background={f.color}></span>{f.label}<span class="font-mono text-xs font-normal tabular-nums text-slate-500 dark:text-slate-400">{f.at?.toLocaleString()}</span></span>
              {/each}
            {/if}
          </dd>
        </div>
      </RunControls>

      {#if error}
        <div class="flex items-start gap-2 border-b border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/50 px-5 py-2.5 text-sm text-rose-800 dark:text-rose-300" role="alert">
          <Icon name="alert" /> {error.message}
        </div>
      {/if}

      <div class="flex flex-1 flex-col gap-px bg-slate-200 dark:bg-slate-800 lg:min-h-0 lg:overflow-y-auto">
        <div class="grid grid-cols-1 gap-px sm:grid-cols-3">
          {#each OPTIMIZERS as o, i (o.value)}
            {@const m = metrics[i]}
            <div class="flex flex-col bg-white dark:bg-slate-900 p-4">
              <div class="mb-2 flex items-center gap-2">
                <span class="h-2.5 w-2.5 rounded-full" style:background={o.color}></span>
                <h2 class={ui.panelTitle}>{o.label}</h2>
                <span class="font-mono text-xs text-slate-500 dark:text-slate-400">lr {rates[o.value]}</span>
                {#if reachedAt[i] !== null}
                  <span class="ml-auto inline-flex items-center gap-1 rounded-full bg-emerald-50 dark:bg-emerald-950/60 px-2 py-0.5 text-[11px] font-medium text-emerald-700 dark:text-emerald-300" title="First step with at least {Math.round(TARGET * 100)}% accuracy">
                    <Icon name="flag" size={11} />{reachedAt[i]?.toLocaleString()}
                  </span>
                {/if}
              </div>
              <div class="aspect-square w-full">
                {#if session}
                  <BoundaryCanvas boundary={boundaries[i] ?? null} points={session.points} labels={session.labels} extent={session.extent} />
                {/if}
              </div>
              <div class="mt-2 flex justify-between font-mono text-xs tabular-nums">
                {#if m?.diverged}
                  <span class="font-sans font-medium text-rose-600 dark:text-rose-400">Diverged: learning rate too high</span>
                {:else}
                  <span class="text-slate-600 dark:text-slate-300">loss {fmtLoss(m?.loss)}</span>
                  <span class="text-slate-600 dark:text-slate-300">{fmtPercent(m?.accuracy)}</span>
                {/if}
              </div>
            </div>
          {/each}
        </div>

        <div class="grid grid-cols-1 gap-px xl:grid-cols-[minmax(0,1fr)_320px] lg:flex-1">
          <div class="flex flex-col bg-white dark:bg-slate-900 p-5">
            <div class="mb-2 flex flex-wrap items-center justify-between gap-2">
              <h2 class={ui.panelTitle}>{LOSS_NAMES[config.loss]} loss</h2>
              <div class="flex items-center gap-3 text-xs text-slate-500 dark:text-slate-400">
                {#each OPTIMIZERS as o (o.value)}
                  <span class="inline-flex items-center gap-1"><span class="h-0.5 w-3 rounded" style:background={o.color}></span>{o.label}</span>
                {/each}
                <label class="inline-flex items-center gap-1"><input type="checkbox" class="accent-indigo-600" bind:checked={logScale} />log</label>
              </div>
            </div>
            <div class="h-56 lg:min-h-56 lg:flex-1">
              <LossChart {steps} {lines} {revision} log={logScale} verb="Race" />
            </div>
          </div>
          <div class="bg-white dark:bg-slate-900 p-5 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
            <h2 class="{ui.panelTitle} mb-2">Why language models use Adam</h2>
            <p>
              <span class="font-medium text-slate-800 dark:text-slate-200">SGD</span> moves every weight by the learning rate times its gradient, so weights with small gradients barely move.
              <span class="font-medium text-slate-800 dark:text-slate-200">Momentum</span> keeps a running average of past gradients, which smooths the path and speeds up steady directions.
            </p>
            <p class="mt-2">
              <span class="font-medium text-slate-800 dark:text-slate-200">Adam</span> also divides each weight's step by the typical size of its own gradients, so every weight moves at a similar pace
              whatever the scale of its gradient. In a language model, gradient sizes differ enormously between layers, and between common and rare tokens.
              That is why GPT-style models are trained with Adam (in its AdamW form), not plain SGD.
            </p>
          </div>
        </div>
      </div>
    </section>
  </div>
</NumpyGate>
