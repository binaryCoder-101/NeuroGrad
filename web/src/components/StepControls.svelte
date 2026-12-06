<script lang="ts">
  import Icon from "./Icon.svelte";

  interface Props {
    step: number;
    total: number;
    playing: boolean;
    speed: number;
    onreset: () => void;
    onback: () => void;
    onstep: () => void;
    onfinish: () => void;
    ontoggleplay: () => void;
    onspeed: (ms: number) => void;
  }
  let { step, total, playing, speed, onreset, onback, onstep, onfinish, ontoggleplay, onspeed }: Props =
    $props();

  const atStart = $derived(step === 0);
  const atEnd = $derived(total > 0 && step >= total);
  const SPEEDS = [
    { label: "Slow", ms: 1400 },
    { label: "Normal", ms: 800 },
    { label: "Fast", ms: 350 },
  ];

  const base =
    "inline-flex h-9 items-center justify-center gap-1.5 rounded-lg border px-3 text-sm font-medium shadow-sm transition disabled:cursor-not-allowed disabled:opacity-40";
  const button = `${base} border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-600 hover:text-slate-900 dark:hover:text-slate-100`;
  const primary = `${base} border-indigo-600 bg-indigo-600 text-white hover:border-indigo-700 hover:bg-indigo-700`;
</script>

<div class="flex flex-col gap-3">
  <div class="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
    <span>Backward pass</span>
    <span class="tabular-nums">Step {step} / {total}</span>
  </div>
  <div class="h-1.5 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700">
    <div
      class="h-full rounded-full bg-indigo-500 transition-all duration-200"
      style:width={total ? `${(100 * step) / total}%` : "0%"}
    ></div>
  </div>

  <div class="flex flex-wrap items-center gap-2">
    <button type="button" class={button} onclick={onreset} disabled={atStart} title="Reset (Home)">
      <Icon name="reset" /><span class="sr-only">Reset</span>
    </button>
    <button type="button" class={button} onclick={onback} disabled={atStart} title="Step back (←)">
      <Icon name="back" /><span class="sr-only">Back</span>
    </button>
    <button type="button" class={primary} onclick={onstep} disabled={atEnd} title="Step (→)">
      Step <Icon name="forward" />
    </button>
    <button type="button" class={button} onclick={ontoggleplay} disabled={total === 0} title="Play / pause (Space)">
      {#if playing}
        <Icon name="pause" /> Pause
      {:else if atEnd}
        <Icon name="replay" /> Replay
      {:else}
        <Icon name="play" filled /> Play
      {/if}
    </button>
    <button type="button" class={button} onclick={onfinish} disabled={atEnd} title="Jump to end (End)">
      <Icon name="end" filled /><span class="sr-only">Finish</span>
    </button>
  </div>

  <div class="flex items-center gap-1 text-xs text-slate-500 dark:text-slate-400">
    <span class="mr-1">Speed</span>
    {#each SPEEDS as s (s.ms)}
      <button
        type="button"
        class="rounded px-2 py-0.5 {speed === s.ms
          ? 'bg-slate-800 dark:bg-slate-700 text-white'
          : 'text-slate-600 dark:text-slate-400 hover:bg-slate-200 dark:hover:bg-slate-700'}"
        onclick={() => onspeed(s.ms)}
      >
        {s.label}
      </button>
    {/each}
  </div>
</div>
