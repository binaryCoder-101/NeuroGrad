<script lang="ts">
  import { fmt, gradOf, opName, truncate } from "../lib/format";
  import type { Preset } from "../lib/presets";
  import Icon from "./Icon.svelte";
  import type { Frame, Num } from "../lib/types";

  interface Props {
    frame: Frame | null;
    step: number;
    total: number;
    labels: Record<string, string>;
    /** The example being shown, if the formula is one of the presets. */
    preset: Preset | undefined;
    /** Whether the inputs still have the example's starting values. */
    atStart: boolean;
    onload: (name: string) => void;
  }
  let { frame, step, total, labels, preset, atStart, onload }: Props = $props();

  const done = $derived(total > 0 && step >= total);
  const nodeLabel = $derived(frame ? labels[frame.node] ?? frame.node : "");
  const isZero = (x: Num) => x === 0;
</script>

<div class="min-h-0 text-sm leading-relaxed">
  {#if !frame}
    <h3 class="font-semibold text-slate-900 dark:text-slate-100">How the backward pass works</h3>
    <p class="mt-1 max-w-prose text-slate-600 dark:text-slate-400">
      Press <kbd class="kbd">Step</kbd> (or the <kbd class="kbd">Right arrow</kbd> key) to run backpropagation one node at a
      time. The output's gradient starts at 1, and the chain rule carries it back through every operation
      until each input knows how much it affects the output.
    </p>
    <div class="mt-3 flex flex-wrap gap-3 text-xs text-slate-600 dark:text-slate-400">
      <span class="legend"><i class="border-slate-500 dark:border-slate-400 bg-slate-100 dark:bg-slate-800"></i>input</span>
      <span class="legend"><i class="border-dashed border-slate-400 dark:border-slate-500 bg-slate-50 dark:bg-slate-950"></i>constant</span>
      <span class="legend"><i class="border-indigo-600 dark:border-indigo-400 border-2 bg-white dark:bg-slate-900"></i>output</span>
      <span class="legend"><i class="border-amber-600 dark:border-amber-500 border-2 bg-amber-100 dark:bg-amber-900/60"></i>current step</span>
      <span class="legend"><i class="border-emerald-600 dark:border-emerald-500 border-2 bg-emerald-100 dark:bg-emerald-900/60"></i>receives gradient</span>
    </div>
  {:else}
    <div class="flex flex-wrap items-baseline gap-x-2">
      <h3 class="font-semibold text-slate-900 dark:text-slate-100">
        {#if frame.kind === "seed"}
          Start at the output, <code class="code">{truncate(nodeLabel, 30)}</code>
        {:else}
          Through the {opName(frame.op ?? "")} that makes
          <code class="code">{truncate(nodeLabel, 30)}</code>
        {/if}
      </h3>
      <span class="text-xs text-slate-500 dark:text-slate-400">{frame.rule}</span>
    </div>

    {#if frame.kind === "seed"}
      <p class="mt-2 font-mono text-[13px]">
        <span class="text-slate-500 dark:text-slate-400">{gradOf(nodeLabel, 30)} =</span>
        <span class="font-semibold text-indigo-700 dark:text-indigo-300">1</span>
      </p>
    {:else}
      <p class="mt-2 text-xs text-slate-500 dark:text-slate-400">
        Gradient arriving at <code class="code">{truncate(nodeLabel, 30)}</code>:
        <span class="font-mono font-semibold text-slate-800 dark:text-slate-200">{fmt(frame.out_grad)}</span>
      </p>
      <ul class="mt-2 space-y-1.5 font-mono text-[13px]">
        {#each frame.updates as u, i (i)}
          <li class="rounded-md bg-emerald-50 dark:bg-emerald-950/60 px-2.5 py-1.5 ring-1 ring-emerald-200 dark:ring-emerald-800">
            <div>
              <span class="font-semibold text-emerald-800 dark:text-emerald-300">{gradOf(u.label, 22)}</span>
              <span class="text-slate-500 dark:text-slate-400">+=</span>
              <span>{truncate(u.formula, 26)}</span>
              <span class="text-slate-500 dark:text-slate-400">× {gradOf(nodeLabel, 18)}</span>
            </div>
            <div class="flex flex-wrap items-center gap-x-1.5 text-slate-600 dark:text-slate-400">
              <span>= {fmt(u.local)} × {fmt(frame.out_grad)} = {fmt(u.contribution)}</span>
              <span class="text-slate-400 dark:text-slate-500"><Icon name="arrow" size={13} /></span>
              {#if isZero(u.before)}
                <span class="font-semibold text-slate-900 dark:text-slate-100">{fmt(u.after)}</span>
              {:else}
                <span>{fmt(u.before)} + {fmt(u.contribution)} =</span>
                <span class="font-semibold text-slate-900 dark:text-slate-100">{fmt(u.after)}</span>
                <span class="ml-1 rounded bg-amber-100 dark:bg-amber-900/60 px-1.5 font-sans text-[11px] text-amber-800 dark:text-amber-300">
                  accumulates: used more than once
                </span>
              {/if}
            </div>
          </li>
        {/each}
      </ul>
    {/if}

    {#if done}
      <div class="mt-3 rounded-md bg-indigo-50 dark:bg-indigo-950/60 px-3 py-2 text-indigo-900 dark:text-indigo-100 ring-1 ring-indigo-200 dark:ring-indigo-800">
        {#if preset}
          <p>
            <span class="font-semibold">What to notice.</span>
            {preset.notice}
          </p>
          {#if !atStart}
            <p class="mt-1 text-xs text-indigo-700 dark:text-indigo-300">
              You've changed the inputs, so the numbers above refer to the example's starting values.
            </p>
          {/if}
          {#if preset.next}
            <button
              type="button"
              onclick={() => onload(preset.next!.name)}
              class="mt-2 inline-flex items-center gap-1 rounded-md bg-white dark:bg-slate-900 px-2.5 py-1 text-xs font-medium text-indigo-700 dark:text-indigo-300 ring-1 ring-indigo-200 dark:ring-indigo-800 hover:bg-indigo-100 dark:hover:bg-indigo-900/60"
            >
              Next: {preset.next.name} <Icon name="arrow" size={13} />
            </button>
            <span class="ml-1.5 text-xs text-indigo-700 dark:text-indigo-300">{preset.next.reason}</span>
          {/if}
        {:else}
          <p>
            <span class="font-semibold">Done.</span> Each input's grad says how much the output changes when
            you nudge that input. Drag an input's slider to watch the gradients update.
          </p>
        {/if}
      </div>
    {/if}
  {/if}
</div>

<style>
  .kbd {
    border-radius: 0.25rem;
    border: 1px solid #cbd5e1;
    background: #fff;
    padding: 0 0.3rem;
    font-size: 0.75rem;
    font-family: var(--font-sans);
  }
  .code {
    border-radius: 0.25rem;
    background: #f1f5f9;
    padding: 0.05rem 0.3rem;
    font-size: 0.85em;
    font-family: var(--font-mono);
  }
  :global(.dark) .kbd {
    border-color: #475569;
    background: #1e293b;
  }
  :global(.dark) .code {
    background: #1e293b;
  }
  .legend {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
  }
  .legend i {
    display: inline-block;
    width: 0.9rem;
    height: 0.65rem;
    border-radius: 0.2rem;
    border-width: 1.5px;
  }
</style>
