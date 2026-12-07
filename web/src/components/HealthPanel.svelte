<script lang="ts">
  // Per-layer gradient norms on a log scale, plus a card for each problem found, with a
  // one-click fix and a note on how large language models deal with the same problem.
  import type { Health, HealthWarning, TrainingConfig, WarningKind } from "../lib/types";
  import { fmtNorm } from "../lib/training";
  import Icon from "./Icon.svelte";

  interface Props {
    health: Health | null;
    onfix: (config: Partial<TrainingConfig>) => void;
  }
  let { health, onfix }: Props = $props();

  // Bars span 1e-7 .. 1e3: healthy layers sit around 1e-2 .. 1.
  const LO = -7;
  const HI = 3;
  const TICKS = [-6, -4, -2, 0, 2];
  const position = (v: number) => Math.min(100, Math.max(1.5, ((Math.log10(v) - LO) / (HI - LO)) * 100));

  const TITLES: Record<WarningKind, string> = {
    nan: "Training blew up",
    exploding: "Exploding gradients",
    vanishing: "Vanishing gradients",
    dead_relu: "Dead ReLUs",
  };

  const LLM_NOTES: Record<WarningKind, string> = {
    nan:
      "Large training runs protect against this with a learning-rate warmup (small steps at first) and by clipping the gradient norm, so one bad batch can't destroy weeks of training.",
    exploding:
      "Language models are trained with gradient clipping for exactly this reason: GPT-3 and Llama 2 both clip the gradient norm to 1.0, so a single huge gradient can't throw the weights off course.",
    vanishing:
      "A transformer is dozens of layers deep, and it trains because of three fixes for this: residual connections give the gradient a shortcut past every layer, LayerNorm keeps activations in range, and initialization is scaled to the depth (GPT-2 scales its residual weights by 1/√N).",
    dead_relu:
      "Most language models replace ReLU with smooth activations that never go completely flat, such as GELU (GPT-2) or SwiGLU (Llama), and warm the learning rate up slowly instead of starting with huge steps.",
  };

  const SEVERE: WarningKind[] = ["nan", "exploding"];

  /** One card per kind of problem, listing every layer it affects. */
  const groups = $derived.by(() => {
    const byKind = new Map<WarningKind, HealthWarning[]>();
    for (const w of health?.warnings ?? []) byKind.set(w.kind, [...(byKind.get(w.kind) ?? []), w]);
    return [...byKind.entries()].map(([kind, list]) => ({ kind, first: list[0], layers: list.map((w) => w.layer) }));
  });

  const flagged = $derived(
    new Map((health?.warnings ?? []).map((w) => [w.layer, SEVERE.includes(w.kind) || w.kind === "vanishing" ? "bad" : "warn"])),
  );
</script>

<div class="flex flex-col gap-4">
  {#if health}
    <div>
      <div class="mb-1 grid grid-cols-[4.5rem_minmax(0,1fr)_3.5rem_4.5rem] gap-x-2 text-[10px] font-medium uppercase tracking-wider text-slate-400 dark:text-slate-500">
        <span>Layer</span><span>Gradient norm (log scale)</span><span></span><span class="text-right">Units</span>
      </div>
      <div class="flex flex-col gap-1">
        {#each health.layers as layer (layer.layer)}
          {@const state = layer.finite ? flagged.get(layer.layer) : "bad"}
          <div
            class="grid grid-cols-[4.5rem_minmax(0,1fr)_3.5rem_4.5rem] items-center gap-x-2 text-xs"
            title="Weights {layer.shape[0]}×{layer.shape[1]} · mean |grad| {fmtNorm(layer.grad_mean_abs)} · weight norm {fmtNorm(layer.weight_norm)} · update/weight {fmtNorm(layer.update_ratio)}"
          >
            <span class="truncate text-slate-700 dark:text-slate-300">
              {layer.layer}<span class="text-slate-400 dark:text-slate-500"> · {layer.shape[0]}×{layer.shape[1]}</span>
            </span>
            <div class="relative h-3 rounded-sm bg-slate-100 dark:bg-slate-800">
              {#each TICKS as t (t)}
                <span class="absolute inset-y-0 w-px bg-slate-200 dark:bg-slate-700" style:left="{((t - LO) / (HI - LO)) * 100}%"></span>
              {/each}
              {#if layer.grad_norm !== null && layer.grad_norm > 0}
                <div
                  class="absolute inset-y-0 left-0 rounded-sm transition-[width] duration-300 {state === 'bad'
                    ? 'bg-rose-500'
                    : state === 'warn'
                      ? 'bg-amber-500'
                      : 'bg-indigo-500'}"
                  style:width="{position(layer.grad_norm)}%"
                ></div>
              {/if}
            </div>
            <span class="text-right font-mono tabular-nums text-slate-600 dark:text-slate-300">{layer.finite ? fmtNorm(layer.grad_norm) : "NaN"}</span>
            <span class="text-right text-slate-500 dark:text-slate-400">
              {#if layer.dead_fraction !== null}
                <span class={layer.dead_fraction >= 0.5 ? "font-medium text-amber-600 dark:text-amber-400" : ""}>{Math.round(100 * layer.dead_fraction)}% dead</span>
              {:else if layer.saturated_fraction !== null}
                <span title="Outputs within 3% of the activation's limits, where its slope is almost 0">{Math.round(100 * layer.saturated_fraction)}% sat.</span>
              {:else if layer.activation === null}
                output
              {/if}
            </span>
          </div>
        {/each}
      </div>
      <div class="mt-1 grid grid-cols-[4.5rem_minmax(0,1fr)_3.5rem_4.5rem] gap-x-2">
        <span></span>
        <div class="relative h-3 font-mono text-[10px] text-slate-400 dark:text-slate-500">
          {#each TICKS as t (t)}
            <span class="absolute -translate-x-1/2" style:left="{((t - LO) / (HI - LO)) * 100}%">{t === 0 ? "1" : `1e${t}`}</span>
          {/each}
        </div>
      </div>
    </div>

    {#if groups.length === 0}
      <div class="flex items-start gap-2 rounded-lg bg-emerald-50 dark:bg-emerald-950/40 px-3 py-2.5 text-xs text-emerald-800 dark:text-emerald-300">
        <span class="mt-px"><Icon name="check" size={13} /></span>
        <span>
          No problems at step {health.step.toLocaleString()}: gradients reach every layer at a sensible size.
          Pick a <span class="font-medium">Break it</span> preset to see what goes wrong.
        </span>
      </div>
    {/if}

    {#each groups as g (g.kind)}
      {@const severe = SEVERE.includes(g.kind)}
      <div
        class="rounded-lg border p-3 text-xs {severe
          ? 'border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/40'
          : 'border-amber-200 dark:border-amber-900 bg-amber-50 dark:bg-amber-950/40'}"
        role="alert"
      >
        <div class="flex items-center gap-2 font-semibold {severe ? 'text-rose-800 dark:text-rose-300' : 'text-amber-900 dark:text-amber-200'}">
          <Icon name="alert" size={14} />
          {TITLES[g.kind]}
          <span class="ml-auto font-normal text-slate-500 dark:text-slate-400">layer{g.layers.length > 1 ? "s" : ""} {g.layers.join(", ")}</span>
        </div>
        <p class="mt-1.5 text-slate-700 dark:text-slate-300">{g.first.message}</p>
        <button
          type="button"
          onclick={() => onfix(g.first.fix.config)}
          class="mt-2.5 inline-flex items-center gap-1.5 rounded-md bg-slate-900 dark:bg-slate-100 px-2.5 py-1.5 font-medium text-white dark:text-slate-900 hover:bg-slate-700 dark:hover:bg-white"
        >
          Try this: {g.first.fix.label} <Icon name="arrow" size={12} />
        </button>
        <p class="mt-2.5 border-t border-slate-900/10 dark:border-white/10 pt-2 text-slate-600 dark:text-slate-400">
          <span class="font-medium text-slate-700 dark:text-slate-300">In language models:</span>
          {LLM_NOTES[g.kind]}
        </p>
      </div>
    {/each}
  {:else}
    <p class="text-xs text-slate-400 dark:text-slate-500">Measuring…</p>
  {/if}
</div>
