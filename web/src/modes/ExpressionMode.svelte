<script lang="ts">
  import ExplanationPanel from "../components/ExplanationPanel.svelte";
  import GraphView from "../components/GraphView.svelte";
  import StepControls from "../components/StepControls.svelte";
  import { asApiError, call } from "../lib/bridge.svelte";
  import { fmt } from "../lib/format";
  import {
    GROUPS,
    PRESETS,
    atStartingValues,
    findPreset,
    presetForSource,
    type Preset,
  } from "../lib/presets";
  import { decodeShare, encodeShare } from "../lib/share";
  import type { ApiError, BuildResult, Num } from "../lib/types";

  const initial = decodeShare(location.hash) ?? PRESETS[0];

  let src = $state(initial.src);
  let values = $state<Record<string, number>>({ ...initial.values });
  let result = $state<BuildResult | null>(null);
  let error = $state<ApiError | null>(null);
  let step = $state(0);
  let playing = $state(false);
  let speed = $state(800);
  let copied = $state(false);
  let requestSeq = 0;

  const frames = $derived(result?.frames ?? []);
  const total = $derived(frames.length);
  const frame = $derived(step > 0 ? (frames[step - 1] ?? null) : null);
  const grads = $derived.by(() => {
    const g: Record<string, Num> = {};
    for (let i = 0; i < Math.min(step, frames.length); i++) {
      for (const u of frames[i].updates) g[u.id] = u.after;
    }
    return g;
  });
  const labels = $derived(
    Object.fromEntries((result?.graph.nodes ?? []).map((n) => [n.id, n.label])),
  );
  const outputNode = $derived(result?.graph.nodes.find((n) => n.id === result?.graph.output));
  const activePreset = $derived(presetForSource(src));
  const atStart = $derived(activePreset ? atStartingValues(activePreset, values) : false);

  function shapeOf(r: BuildResult) {
    return JSON.stringify([r.graph.nodes.map((n) => [n.label, n.op]), r.graph.edges.length]);
  }

  // Rebuild the graph whenever the formula or any input value changes (debounced).
  $effect(() => {
    const currentSrc = src;
    const currentValues = JSON.stringify(values);
    const seq = ++requestSeq;
    const timer = setTimeout(async () => {
      try {
        const r = await call<BuildResult>("expression_build", {
          src: currentSrc,
          values: JSON.parse(currentValues),
        });
        if (seq !== requestSeq) return;
        // Same graph with new numbers: keep the current step, so dragging a value
        // shows the gradients changing live. A different graph starts over.
        const sameShape = result !== null && shapeOf(result) === shapeOf(r);
        if (!sameShape) {
          step = 0;
          playing = false;
        }
        result = r;
        error = null;
        const shared = Object.fromEntries(r.inputs.map((i) => [i.name, i.value]));
        history.replaceState(null, "", `#e=${encodeShare({ src: currentSrc, values: shared })}`);
      } catch (err) {
        if (seq === requestSeq) error = asApiError(err);
      }
    }, 120);
    return () => clearTimeout(timer);
  });

  // Auto-advance while playing.
  $effect(() => {
    if (!playing) return;
    const timer = setInterval(() => {
      if (step >= total) playing = false;
      else step += 1;
    }, speed);
    return () => clearInterval(timer);
  });

  function loadPreset(p: Preset) {
    src = p.src;
    values = { ...p.values };
  }

  function loadPresetByName(name: string) {
    const p = findPreset(name);
    if (p) loadPreset(p);
  }

  function setValue(name: string, raw: string) {
    const v = Number(raw);
    if (raw.trim() !== "" && Number.isFinite(v)) values[name] = v;
  }

  const controls = {
    onreset: () => ((playing = false), (step = 0)),
    onback: () => ((playing = false), (step = Math.max(0, step - 1))),
    onstep: () => ((playing = false), (step = Math.min(total, step + 1))),
    onfinish: () => ((playing = false), (step = total)),
    ontoggleplay: () => {
      if (!playing && step >= total) step = 0;
      playing = !playing;
    },
    onspeed: (ms: number) => (speed = ms),
  };

  function onkeydown(event: KeyboardEvent) {
    const target = event.target as HTMLElement;
    if (target.closest("input, textarea, select, [contenteditable]")) return;
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const actions: Record<string, () => void> = {
      ArrowRight: controls.onstep,
      ArrowLeft: controls.onback,
      " ": controls.ontoggleplay,
      Home: controls.onreset,
      End: controls.onfinish,
    };
    const action = actions[event.key];
    if (action && total > 0) {
      event.preventDefault();
      action();
    }
  }

  async function copyLink() {
    await navigator.clipboard.writeText(location.href);
    copied = true;
    setTimeout(() => (copied = false), 1500);
  }
</script>

<svelte:window {onkeydown} />

<div class="grid grid-cols-1 lg:h-full lg:min-h-0 lg:grid-cols-[360px_minmax(0,1fr)]">
  <!-- Left: formula, presets, inputs -->
  <aside class="flex flex-col gap-6 border-b border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-5 lg:min-h-0 lg:overflow-y-auto lg:border-r lg:border-b-0">
    <section>
      <div class="flex items-center justify-between">
        <label for="formula" class="text-sm font-semibold text-slate-900 dark:text-slate-100">Formula</label>
        <button
          type="button"
          class="text-xs font-medium text-indigo-600 dark:text-indigo-400 hover:text-indigo-800 dark:hover:text-indigo-200"
          onclick={copyLink}
        >
          {copied ? "Link copied ✓" : "Copy link"}
        </button>
      </div>
      <textarea
        id="formula"
        bind:value={src}
        rows={Math.min(10, Math.max(4, src.split("\n").length + 1))}
        spellcheck="false"
        autocomplete="off"
        class="mt-2 w-full resize-y rounded-lg border bg-slate-50 dark:bg-slate-950 px-3 py-2 font-mono text-[13px] leading-relaxed text-slate-900 dark:text-slate-100 outline-none focus:bg-white dark:focus:bg-slate-900 focus:ring-2 {error
          ? 'border-rose-300 dark:border-rose-700 focus:ring-rose-200 dark:focus:ring-rose-800'
          : 'border-slate-200 dark:border-slate-700 focus:ring-indigo-200 dark:focus:ring-indigo-800'}"
      ></textarea>
      {#if error}
        <p class="mt-1.5 text-xs text-rose-700 dark:text-rose-400" role="alert">
          {#if error.line}<span class="font-medium">Line {error.line}{error.col ? `, col ${error.col}` : ""}:</span>{/if}
          {error.message}
        </p>
      {:else}
        <p class="mt-1.5 text-xs text-slate-500 dark:text-slate-400">
          One <code class="font-mono">name = …</code> per line; the last line is the output. Supports
          <code class="font-mono">+ - * / **</code>, <code class="font-mono">tanh exp log relu sigmoid</code>.
        </p>
      {/if}
    </section>

    <section>
      <h2 class="text-sm font-semibold text-slate-900 dark:text-slate-100">Examples</h2>
      <div class="mt-2 flex flex-col gap-4">
        {#each GROUPS as group (group)}
          <div>
            <h3 class="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400 dark:text-slate-500">{group}</h3>
            <div class="flex flex-col gap-1.5">
              {#each PRESETS.filter((p) => p.group === group) as preset (preset.name)}
                <button
                  type="button"
                  onclick={() => loadPreset(preset)}
                  aria-pressed={activePreset?.name === preset.name}
                  class="rounded-lg border px-3 py-2 text-left transition {activePreset?.name === preset.name
                    ? 'border-indigo-300 dark:border-indigo-700 bg-indigo-50 dark:bg-indigo-950/60'
                    : 'border-slate-200 dark:border-slate-700 hover:border-slate-300 dark:hover:border-slate-600 hover:bg-slate-50 dark:hover:bg-slate-950'}"
                >
                  <div class="text-sm font-medium text-slate-900 dark:text-slate-100">{preset.name}</div>
                  <div class="text-xs text-slate-500 dark:text-slate-400">{preset.blurb}</div>
                </button>
              {/each}
            </div>
          </div>
        {/each}
      </div>
    </section>

    {#if result}
      <section>
        <div class="flex items-baseline justify-between">
          <h2 class="text-sm font-semibold text-slate-900 dark:text-slate-100">Inputs</h2>
          <span class="text-xs text-slate-500 dark:text-slate-400">value · grad</span>
        </div>
        {#if result.inputs.length === 0}
          <p class="mt-2 text-xs text-slate-500 dark:text-slate-400">This formula has no inputs, only constants.</p>
        {/if}
        <div class="mt-2 flex flex-col gap-3">
          {#each result.inputs as input (input.name)}
            {@const value = values[input.name] ?? input.value}
            {@const grad = grads[input.id]}
            <div>
              <div class="flex items-center gap-2">
                <span class="w-14 truncate font-mono text-sm font-medium text-slate-800 dark:text-slate-200" title={input.name}>
                  {input.name}
                </span>
                <input
                  type="number"
                  step="0.1"
                  {value}
                  oninput={(e) => setValue(input.name, e.currentTarget.value)}
                  class="w-24 rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2 py-1 font-mono text-sm outline-none focus:bg-white dark:focus:bg-slate-900 focus:ring-2 focus:ring-indigo-200 dark:focus:ring-indigo-800"
                  aria-label="{input.name} value"
                />
                <span
                  class="ml-auto rounded-md px-2 py-1 font-mono text-xs tabular-nums {grad === undefined
                    ? 'text-slate-400 dark:text-slate-500'
                    : 'bg-emerald-50 dark:bg-emerald-950/60 text-emerald-800 dark:text-emerald-300 ring-1 ring-emerald-200 dark:ring-emerald-800'}"
                  title="d(output)/d({input.name})"
                >
                  {grad === undefined ? "—" : fmt(grad)}
                </span>
              </div>
              <input
                type="range"
                min={Math.min(-5, value)}
                max={Math.max(5, value)}
                step="0.01"
                {value}
                oninput={(e) => setValue(input.name, e.currentTarget.value)}
                class="mt-1 w-full accent-indigo-600"
                aria-label="{input.name} slider"
              />
            </div>
          {/each}
        </div>
        {#if outputNode}
          <div class="mt-4 flex items-center justify-between rounded-lg bg-slate-900 dark:bg-slate-800 px-3 py-2 text-sm text-white">
            <span class="font-mono">{outputNode.label}</span>
            <span class="font-mono tabular-nums">{fmt(outputNode.data)}</span>
          </div>
        {/if}
      </section>
    {/if}
  </aside>

  <!-- Right: graph above, controls and explanation below -->
  <section class="flex min-h-[70vh] flex-col lg:min-h-0">
    <div class="dot-grid relative min-h-[320px] flex-1">
      {#if result}
        <GraphView graph={result.graph} {grads} {frame} stale={error !== null} />
      {:else if error}
        <div class="flex h-full items-center justify-center p-6 text-sm text-slate-500 dark:text-slate-400">
          Fix the formula to see its graph.
        </div>
      {/if}
    </div>
    <div class="grid gap-6 border-t border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-5 md:grid-cols-[320px_minmax(0,1fr)]">
      <StepControls {step} {total} {playing} {speed} {...controls} />
      <ExplanationPanel
        {frame}
        {step}
        {total}
        {labels}
        preset={activePreset}
        {atStart}
        onload={loadPresetByName}
      />
    </div>
  </section>
</div>
