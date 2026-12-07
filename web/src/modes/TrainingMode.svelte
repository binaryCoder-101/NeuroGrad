<script lang="ts">
  import BoundaryCanvas from "../components/BoundaryCanvas.svelte";
  import Icon from "../components/Icon.svelte";
  import LossChart from "../components/LossChart.svelte";
  import Segmented from "../components/Segmented.svelte";
  import { asApiError, call, ensureNumpy, runtime } from "../lib/bridge.svelte";
  import { classColor } from "../lib/classes";
  import type { ApiError, Boundary, Metrics, TrainingConfig, TrainingSession } from "../lib/types";

  // ---- configuration ----------------------------------------------------------------

  const DATASETS = [
    { id: "spiral3", label: "Spiral · 3 classes", dataset: "spiral", n_classes: 3 },
    { id: "spiral2", label: "Spiral · 2 classes", dataset: "spiral", n_classes: 2 },
    { id: "moons", label: "Moons", dataset: "moons", n_classes: 2 },
    { id: "circles", label: "Circles", dataset: "circles", n_classes: 2 },
    { id: "xor", label: "XOR", dataset: "xor", n_classes: 2 },
  ] as const;

  const INITS = [
    { value: "default", label: "Default (PyTorch)" },
    { value: "xavier", label: "Xavier (for tanh)" },
    { value: "he", label: "He (for ReLU)" },
    { value: "too_small", label: "Too small (broken)" },
    { value: "too_large", label: "Too large (broken)" },
  ] as const;

  const LEARNING_RATES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3];
  const RECOMMENDED_LR = { sgd: 0.3, momentum: 0.1, adam: 0.01 } as const;
  const BATCH_SIZES = [null, 8, 16, 32, 64, 128];

  const DEFAULT: TrainingConfig = {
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

  let config = $state<TrainingConfig>({ ...DEFAULT, hidden: [...DEFAULT.hidden] });
  let hiddenText = $state(DEFAULT.hidden.join(", "));
  let hiddenError = $state("");

  const datasetId = $derived(
    DATASETS.find((d) => d.dataset === config.dataset && d.n_classes === (config.dataset === "spiral" ? config.n_classes : 2))?.id,
  );
  const classes = $derived(config.dataset === "spiral" ? config.n_classes : 2);

  function pickDataset(id: string) {
    const d = DATASETS.find((x) => x.id === id)!;
    config.dataset = d.dataset;
    config.n_classes = d.n_classes;
    if (d.n_classes > 2) config.loss = "cross_entropy"; // bce and hinge are binary-only
  }

  function pickOptimizer(name: TrainingConfig["optimizer"]) {
    config.optimizer = name;
    config.lr = RECOMMENDED_LR[name];
  }

  function setHidden(text: string) {
    hiddenText = text;
    const parts = text.split(/[\s,]+/).filter(Boolean);
    const sizes = parts.map(Number);
    if (parts.length === 0) {
      hiddenError = "Add at least one layer, e.g. 16, 16";
    } else if (parts.length > 6) {
      hiddenError = "At most 6 hidden layers";
    } else if (!sizes.every((n) => Number.isInteger(n) && n >= 1 && n <= 128)) {
      hiddenError = "Layer sizes must be whole numbers from 1 to 128";
    } else {
      hiddenError = "";
      if (sizes.join() !== config.hidden.join()) config.hidden = sizes;
    }
  }

  // ---- session state ----------------------------------------------------------------

  let session = $state.raw<TrainingSession | null>(null);
  let boundary = $state.raw<Boundary | null>(null);
  let metrics = $state<Metrics | null>(null);
  let error = $state<ApiError | null>(null);
  let training = $state(false);
  let stepsPerSecond = $state(0);

  // History arrays are raw state: pushing to them isn't tracked (cheap for long runs),
  // `revision` tells the chart to redraw, and replacing them passes the new arrays down.
  let steps = $state.raw<number[]>([]);
  let losses = $state.raw<(number | null)[]>([]);
  let accuracies = $state.raw<(number | null)[]>([]);
  let revision = $state(0);
  const MAX_POINTS = 4000;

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
      await refreshBoundary(gen);
    } catch (err) {
      if (gen === generation) error = asApiError(err);
    }
  }

  // Load NumPy, then (re)create the session whenever the configuration changes.
  ensureNumpy();
  $effect(() => {
    if (runtime.numpy !== "ready") return;
    void JSON.stringify(config);
    const timer = setTimeout(create, 120);
    return () => clearTimeout(timer);
  });

  // ---- the training loop ------------------------------------------------------------

  const TARGET_MS = 30; // per worker call; the step count adapts to hit it
  const BOUNDARY_EVERY_MS = 120;
  const nextFrame = () => new Promise((resolve) => requestAnimationFrame(resolve));

  async function loop() {
    const gen = generation;
    let batch = 5;
    let lastBoundary = 0;
    let windowStart = performance.now();
    let windowSteps = 0;
    try {
      while (training && gen === generation) {
        const t0 = performance.now();
        const m = await call<Metrics>("training_step", { n_steps: batch });
        if (gen !== generation) return;
        const elapsed = performance.now() - t0;
        windowSteps += m.step - (metrics?.step ?? 0);
        record(m);
        batch = Math.max(1, Math.min(500, Math.round(batch * Math.min(2, TARGET_MS / Math.max(elapsed, 1)))));

        if (performance.now() - lastBoundary > BOUNDARY_EVERY_MS || m.diverged) {
          await refreshBoundary(gen);
          lastBoundary = performance.now();
        }
        const now = performance.now();
        if (now - windowStart > 500) {
          stepsPerSecond = (1000 * windowSteps) / (now - windowStart);
          windowStart = now;
          windowSteps = 0;
        }
        if (m.diverged) training = false;
        await nextFrame();
      }
    } catch (err) {
      if (gen === generation) error = asApiError(err);
      training = false;
    }
    if (gen === generation) {
      stepsPerSecond = 0;
      await refreshBoundary(gen).catch(() => {});
    }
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
      await refreshBoundary(gen);
    } catch (err) {
      error = asApiError(err);
    }
  }

  function newSeed() {
    config.seed = Math.floor(Math.random() * 10000);
  }

  function onkeydown(event: KeyboardEvent) {
    const target = event.target as HTMLElement;
    if (target.closest("input, textarea, select, [contenteditable]")) return;
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key === " ") {
      event.preventDefault();
      toggleTraining();
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      stepOnce();
    }
  }

  $effect(() => () => {
    generation++; // leaving the mode stops the loop
  });

  // ---- display helpers --------------------------------------------------------------

  const fmtLoss = (v: number | null | undefined) => (v == null ? "—" : v < 0.001 ? v.toExponential(1) : v.toFixed(3));
  const fmtNorm = (v: number | null | undefined) => (v == null ? "—" : v >= 100 || v < 0.01 ? v.toExponential(1) : v.toFixed(2));
  const lossName = $derived(
    { cross_entropy: "Cross-entropy", bce: "Binary cross-entropy", hinge: "Hinge" }[config.loss],
  );

  const base =
    "inline-flex h-9 items-center justify-center gap-1.5 rounded-lg border px-3 text-sm font-medium shadow-sm transition disabled:cursor-not-allowed disabled:opacity-40";
  const button = `${base} border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-600 hover:text-slate-900 dark:hover:text-slate-100`;
  const primary = `${base} border-indigo-600 bg-indigo-600 text-white hover:border-indigo-700 hover:bg-indigo-700`;
  const field = "w-full rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2 py-1 text-sm outline-none focus:bg-white dark:focus:bg-slate-900 focus:ring-2 focus:ring-indigo-200 dark:focus:ring-indigo-800";
  const heading = "mb-1.5 flex items-baseline justify-between text-xs font-medium text-slate-700 dark:text-slate-300";
  const groupTitle = "mb-3 text-[11px] font-semibold uppercase tracking-wider text-slate-400 dark:text-slate-500";
</script>

<svelte:window {onkeydown} />

{#if runtime.numpy !== "ready"}
  <div class="flex flex-1 items-center justify-center p-6 lg:h-full">
    <div class="w-full max-w-md rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-7 shadow-sm">
      {#if runtime.numpy === "failed"}
        <h2 class="text-lg font-semibold text-slate-900 dark:text-slate-100">NumPy couldn't load</h2>
        <pre class="mt-3 overflow-x-auto rounded-lg bg-rose-50 dark:bg-rose-950/60 p-3 text-xs text-rose-800 dark:text-rose-300">{runtime.numpyError}</pre>
        <button type="button" class="{primary} mt-4" onclick={() => ((runtime.numpy = "idle"), ensureNumpy())}>Try again</button>
      {:else}
        <div class="flex items-center gap-3">
          <span class="h-5 w-5 animate-spin rounded-full border-2 border-indigo-200 dark:border-indigo-900 border-t-indigo-600"></span>
          <h2 class="font-semibold text-slate-900 dark:text-slate-100">Loading NumPy…</h2>
        </div>
        <p class="mt-2 text-sm text-slate-600 dark:text-slate-400">
          Training mode runs NeuroGrad's tensor engine, which works on whole NumPy arrays at once. It's
          loaded the first time you open this mode.
        </p>
      {/if}
    </div>
  </div>
{:else}
  <div class="grid grid-cols-1 lg:h-full lg:min-h-0 lg:grid-cols-[320px_minmax(0,1fr)]">
    <!-- Left: configuration. Every change starts a fresh network. -->
    <aside class="flex flex-col gap-6 border-b border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-5 lg:min-h-0 lg:overflow-y-auto lg:border-r lg:border-b-0">
      <section>
        <h2 class={groupTitle}>Data</h2>
        <div class="flex flex-col gap-4">
          <div>
            <label for="dataset" class={heading}>Dataset</label>
            <select id="dataset" class={field} value={datasetId} onchange={(e) => pickDataset(e.currentTarget.value)}>
              {#each DATASETS as d (d.id)}<option value={d.id}>{d.label}</option>{/each}
            </select>
          </div>
          <div>
            <label for="noise" class={heading}>Noise <span class="font-mono tabular-nums text-slate-500 dark:text-slate-400">{config.noise.toFixed(2)}</span></label>
            <input id="noise" type="range" min="0" max="0.3" step="0.01" bind:value={config.noise} class="w-full accent-indigo-600" />
          </div>
          <div>
            <label for="samples" class={heading}>Points <span class="font-mono tabular-nums text-slate-500 dark:text-slate-400">{config.n_samples}</span></label>
            <input id="samples" type="range" min="60" max="600" step="30" bind:value={config.n_samples} class="w-full accent-indigo-600" />
          </div>
        </div>
      </section>

      <section>
        <h2 class={groupTitle}>Network</h2>
        <div class="flex flex-col gap-4">
          <div>
            <label for="hidden" class={heading}>Hidden layers <span class="font-normal text-slate-500 dark:text-slate-400">units per layer</span></label>
            <input
              id="hidden"
              class="{field} font-mono {hiddenError ? 'border-rose-300 dark:border-rose-700' : ''}"
              value={hiddenText}
              oninput={(e) => setHidden(e.currentTarget.value)}
              spellcheck="false"
              autocomplete="off"
            />
            {#if hiddenError}
              <p class="mt-1 text-xs text-rose-700 dark:text-rose-400" role="alert">{hiddenError}</p>
            {:else}
              <p class="mt-1 flex flex-wrap items-center gap-x-1 text-xs text-slate-500 dark:text-slate-400">
                {#each ["2 inputs", ...config.hidden.map(String), `${config.loss === "cross_entropy" ? classes : 1} out`] as part, i (i)}
                  {#if i > 0}<Icon name="arrow" size={11} />{/if}<span>{part}</span>
                {/each}
                {#if session}<span class="ml-1">· {session.n_params.toLocaleString()} parameters</span>{/if}
              </p>
            {/if}
          </div>
          <div>
            <span class={heading}>Activation</span>
            <Segmented
              label="Activation"
              value={config.activation}
              onchange={(v) => (config.activation = v)}
              options={[
                { value: "tanh", label: "tanh" },
                { value: "relu", label: "ReLU" },
                { value: "sigmoid", label: "sigmoid" },
              ]}
            />
          </div>
          <div>
            <label for="init" class={heading}>Initialization</label>
            <select id="init" class={field} bind:value={config.init}>
              {#each INITS as i (i.value)}<option value={i.value}>{i.label}</option>{/each}
            </select>
          </div>
        </div>
      </section>

      <section>
        <h2 class={groupTitle}>Training</h2>
        <div class="flex flex-col gap-4">
          <div>
            <span class={heading}>Loss</span>
            <Segmented
              label="Loss"
              value={config.loss}
              onchange={(v) => (config.loss = v)}
              options={[
                { value: "cross_entropy", label: "Cross-entropy" },
                { value: "bce", label: "BCE", disabled: classes > 2, title: classes > 2 ? "Binary cross-entropy needs 2 classes" : "Binary cross-entropy (one output)" },
                { value: "hinge", label: "Hinge", disabled: classes > 2, title: classes > 2 ? "Hinge loss needs 2 classes" : "SVM max-margin loss (one output)" },
              ]}
            />
          </div>
          <div>
            <span class={heading}>Optimizer</span>
            <Segmented
              label="Optimizer"
              value={config.optimizer}
              onchange={pickOptimizer}
              options={[
                { value: "sgd", label: "SGD" },
                { value: "momentum", label: "Momentum" },
                { value: "adam", label: "Adam" },
              ]}
            />
          </div>
          <div class="grid grid-cols-2 gap-3">
            <div>
              <label for="lr" class={heading}>Learning rate</label>
              <select id="lr" class="{field} font-mono" value={config.lr} onchange={(e) => (config.lr = Number(e.currentTarget.value))}>
                {#each LEARNING_RATES as lr (lr)}
                  <option value={lr}>{lr}{lr === RECOMMENDED_LR[config.optimizer] ? " (suggested)" : ""}</option>
                {/each}
              </select>
            </div>
            <div>
              <label for="batch" class={heading}>Batch size</label>
              <select id="batch" class={field} value={config.batch_size ?? "full"} onchange={(e) => (config.batch_size = e.currentTarget.value === "full" ? null : Number(e.currentTarget.value))}>
                {#each BATCH_SIZES as b (b)}<option value={b ?? "full"}>{b ?? "All points"}</option>{/each}
              </select>
            </div>
          </div>
          <label class="flex items-center gap-2 text-xs font-medium text-slate-700 dark:text-slate-300">
            <input type="checkbox" class="accent-indigo-600" checked={config.clip !== null} onchange={(e) => (config.clip = e.currentTarget.checked ? 1 : null)} />
            Clip gradient norm to 1
          </label>
          <div class="flex items-center gap-2">
            <label for="seed" class="text-xs font-medium text-slate-700 dark:text-slate-300">Seed</label>
            <input id="seed" type="number" min="0" class="{field} w-24 font-mono" value={config.seed} onchange={(e) => (config.seed = Math.max(0, Math.floor(Number(e.currentTarget.value) || 0)))} />
            <button type="button" class="{button} h-8 px-2" onclick={newSeed} title="New random seed (new data and starting weights)">
              <Icon name="shuffle" size={14} /><span class="sr-only">New seed</span>
            </button>
          </div>
        </div>
      </section>
    </aside>

    <!-- Right: controls, then the boundary and the curves. -->
    <section class="flex flex-col lg:min-h-0">
      <div class="flex flex-wrap items-center gap-x-6 gap-y-3 border-b border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-5 py-3">
        <div class="flex items-center gap-2">
          <button type="button" class="{primary} w-24" onclick={toggleTraining} disabled={!session || metrics?.diverged} title="Train / pause (Space)">
            {#if training}<Icon name="pause" /> Pause{:else}<Icon name="play" filled /> Train{/if}
          </button>
          <button type="button" class={button} onclick={stepOnce} disabled={!session || metrics?.diverged} title="One optimizer step (→)">
            Step <Icon name="forward" />
          </button>
          <button type="button" class={button} onclick={create} title="New network, same settings">
            <Icon name="reset" /> Reset
          </button>
        </div>
        <dl class="flex flex-wrap gap-x-6 gap-y-1 text-sm">
          <div><dt class="text-[11px] font-medium uppercase tracking-wider text-slate-400 dark:text-slate-500">Step</dt><dd class="font-mono tabular-nums">{metrics?.step.toLocaleString() ?? "—"}</dd></div>
          <div><dt class="text-[11px] font-medium uppercase tracking-wider text-slate-400 dark:text-slate-500">Loss</dt><dd class="font-mono tabular-nums text-indigo-600 dark:text-indigo-400">{fmtLoss(metrics?.loss)}</dd></div>
          <div><dt class="text-[11px] font-medium uppercase tracking-wider text-slate-400 dark:text-slate-500">Accuracy</dt><dd class="font-mono tabular-nums text-emerald-600 dark:text-emerald-400">{metrics?.accuracy == null ? "—" : `${(100 * metrics.accuracy).toFixed(1)}%`}</dd></div>
          <div><dt class="text-[11px] font-medium uppercase tracking-wider text-slate-400 dark:text-slate-500" title="Gradient norm before clipping, at the last step">Grad norm</dt><dd class="font-mono tabular-nums">{fmtNorm(metrics?.grad_norm)}</dd></div>
          <div><dt class="text-[11px] font-medium uppercase tracking-wider text-slate-400 dark:text-slate-500">Steps / s</dt><dd class="font-mono tabular-nums">{training && stepsPerSecond ? Math.round(stepsPerSecond).toLocaleString() : "—"}</dd></div>
        </dl>
      </div>

      {#if error}
        <div class="flex items-start gap-2 border-b border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/50 px-5 py-2.5 text-sm text-rose-800 dark:text-rose-300" role="alert">
          <Icon name="alert" /> {error.message}
        </div>
      {:else if metrics?.diverged}
        <div class="flex items-start gap-2 border-b border-amber-200 dark:border-amber-900 bg-amber-50 dark:bg-amber-950/50 px-5 py-2.5 text-sm text-amber-900 dark:text-amber-200" role="alert">
          <Icon name="alert" />
          <span><span class="font-medium">Training diverged:</span> the loss stopped being a finite number. Lower the learning rate or turn on gradient clipping, then press Reset.</span>
        </div>
      {/if}

      <div class="grid flex-1 grid-cols-1 gap-px bg-slate-200 dark:bg-slate-800 lg:min-h-0 xl:grid-cols-2">
        <div class="flex min-h-0 flex-col bg-white dark:bg-slate-900 p-5">
          <div class="mb-3 flex flex-wrap items-baseline justify-between gap-2">
            <h2 class="text-sm font-semibold text-slate-900 dark:text-slate-100">Decision boundary</h2>
            <div class="flex items-center gap-3 text-xs text-slate-500 dark:text-slate-400">
              {#each Array.from({ length: classes }, (_, k) => k) as k (k)}
                <span class="inline-flex items-center gap-1"><span class="h-2.5 w-2.5 rounded-full" style:background={classColor(k)}></span>class {k}</span>
              {/each}
            </div>
          </div>
          <div class="aspect-square w-full lg:aspect-auto lg:min-h-0 lg:flex-1">
            {#if session}
              <BoundaryCanvas {boundary} points={session.points} labels={session.labels} extent={session.extent} />
            {/if}
          </div>
          <p class="mt-3 text-xs text-slate-500 dark:text-slate-400">
            The background is the network's prediction for every point in the plane. Stronger colour means a more confident prediction.
          </p>
        </div>

        <div class="flex min-h-0 flex-col bg-white dark:bg-slate-900 p-5">
          <div class="mb-3 flex flex-wrap items-baseline justify-between gap-2">
            <h2 class="text-sm font-semibold text-slate-900 dark:text-slate-100">Loss and accuracy</h2>
            <div class="flex items-center gap-3 text-xs text-slate-500 dark:text-slate-400">
              <span class="inline-flex items-center gap-1"><span class="h-0.5 w-3 rounded bg-indigo-500"></span>{lossName} (left)</span>
              <span class="inline-flex items-center gap-1"><span class="h-0.5 w-3 rounded bg-emerald-500"></span>accuracy (right)</span>
            </div>
          </div>
          <div class="h-64 lg:h-auto lg:min-h-0 lg:flex-1">
            <LossChart {steps} {losses} {accuracies} {revision} />
          </div>
          <p class="mt-3 text-xs text-slate-500 dark:text-slate-400">
            {#if config.loss === "cross_entropy"}
              Cross-entropy is the loss language models are trained with: −log of the probability the network gives the right answer.
              Guessing at random scores log {classes} ≈ {Math.log(classes).toFixed(3)}, which is where training starts.
            {:else if config.loss === "bce"}
              Binary cross-entropy: one output, squashed by a sigmoid into the probability of class 1. Random guessing scores log 2 ≈ 0.693.
            {:else}
              Hinge loss only cares about the sign of the output and a margin of 1, so it reaches exactly 0 once every point is classified with room to spare.
            {/if}
            Loss and accuracy are measured on all {config.n_samples} points{config.batch_size ? `, though each step only sees a batch of ${config.batch_size}` : ""}.
          </p>
        </div>
      </div>
    </section>
  </div>
{/if}
