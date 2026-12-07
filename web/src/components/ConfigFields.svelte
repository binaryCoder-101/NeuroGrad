<script lang="ts">
  // The data, network and training settings shared by Training mode and the race.
  // Each mode renders its own optimizer controls into the `optimizer` slot.
  import type { Snippet } from "svelte";
  import { untrack } from "svelte";
  import {
    BATCH_SIZES,
    DATASETS,
    INITS,
    MAX_HIDDEN_LAYERS,
    classesOf,
    ui,
  } from "../lib/training";
  import type { TrainingConfig } from "../lib/types";
  import Icon from "./Icon.svelte";
  import Segmented from "./Segmented.svelte";

  interface Props {
    config: TrainingConfig;
    nParams: number | null;
    optimizer: Snippet;
  }
  let { config = $bindable(), nParams, optimizer }: Props = $props();

  const classes = $derived(classesOf(config));
  const datasetId = $derived(
    DATASETS.find((d) => d.dataset === config.dataset && d.n_classes === classes)?.id,
  );

  function pickDataset(id: string) {
    const d = DATASETS.find((x) => x.id === id)!;
    config.dataset = d.dataset;
    config.n_classes = d.n_classes;
    if (d.n_classes > 2) config.loss = "cross_entropy"; // bce and hinge are binary-only
  }

  // The hidden-layer box holds free text; config.hidden only changes when it parses.
  let hiddenText = $state(untrack(() => config.hidden.join(", ")));
  let hiddenError = $state("");

  function parseHidden(text: string): number[] | string {
    const parts = text.split(/[\s,]+/).filter(Boolean);
    const sizes = parts.map(Number);
    if (parts.length === 0) return "Add at least one layer, e.g. 16, 16";
    if (parts.length > MAX_HIDDEN_LAYERS) return `At most ${MAX_HIDDEN_LAYERS} hidden layers`;
    if (!sizes.every((n) => Number.isInteger(n) && n >= 1 && n <= 128)) {
      return "Layer sizes must be whole numbers from 1 to 128";
    }
    return sizes;
  }

  function setHidden(text: string) {
    hiddenText = text;
    const parsed = parseHidden(text);
    hiddenError = typeof parsed === "string" ? parsed : "";
    if (typeof parsed !== "string" && parsed.join() !== config.hidden.join()) config.hidden = parsed;
  }

  // A preset or a one-click fix can change the layers from outside: show them.
  $effect(() => {
    const layers = config.hidden.join(", ");
    const shown = untrack(() => parseHidden(hiddenText));
    if (typeof shown === "string" || shown.join(", ") !== layers) {
      hiddenText = layers;
      hiddenError = "";
    }
  });

  function newSeed() {
    config.seed = Math.floor(Math.random() * 10000);
  }
</script>

<section>
  <h2 class={ui.groupTitle}>Data</h2>
  <div class="flex flex-col gap-4">
    <div>
      <label for="dataset" class={ui.heading}>Dataset</label>
      <select id="dataset" class={ui.field} value={datasetId} onchange={(e) => pickDataset(e.currentTarget.value)}>
        {#each DATASETS as d (d.id)}<option value={d.id}>{d.label}</option>{/each}
      </select>
    </div>
    <div>
      <label for="noise" class={ui.heading}>Noise <span class="font-mono tabular-nums text-slate-500 dark:text-slate-400">{config.noise.toFixed(2)}</span></label>
      <input id="noise" type="range" min="0" max="0.3" step="0.01" bind:value={config.noise} class="w-full accent-indigo-600" />
    </div>
    <div>
      <label for="samples" class={ui.heading}>Points <span class="font-mono tabular-nums text-slate-500 dark:text-slate-400">{config.n_samples}</span></label>
      <input id="samples" type="range" min="60" max="600" step="30" bind:value={config.n_samples} class="w-full accent-indigo-600" />
    </div>
  </div>
</section>

<section>
  <h2 class={ui.groupTitle}>Network</h2>
  <div class="flex flex-col gap-4">
    <div>
      <label for="hidden" class={ui.heading}>Hidden layers <span class="font-normal text-slate-500 dark:text-slate-400">units per layer</span></label>
      <input
        id="hidden"
        class="{ui.field} font-mono {hiddenError ? 'border-rose-300 dark:border-rose-700' : ''}"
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
          {#if nParams !== null}<span class="ml-1">· {nParams.toLocaleString()} parameters</span>{/if}
        </p>
      {/if}
    </div>
    <div>
      <span class={ui.heading}>Activation</span>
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
      <label for="init" class={ui.heading}>Initialization</label>
      <select id="init" class={ui.field} bind:value={config.init}>
        {#each INITS as i (i.value)}<option value={i.value}>{i.label}</option>{/each}
      </select>
    </div>
  </div>
</section>

<section>
  <h2 class={ui.groupTitle}>Training</h2>
  <div class="flex flex-col gap-4">
    <div>
      <span class={ui.heading}>Loss</span>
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
    {@render optimizer()}
    <div>
      <label for="batch" class={ui.heading}>Batch size</label>
      <select id="batch" class={ui.field} value={config.batch_size ?? "full"} onchange={(e) => (config.batch_size = e.currentTarget.value === "full" ? null : Number(e.currentTarget.value))}>
        {#each BATCH_SIZES as b (b)}<option value={b ?? "full"}>{b ?? "All points"}</option>{/each}
      </select>
    </div>
    <label class="flex items-center gap-2 text-xs font-medium text-slate-700 dark:text-slate-300">
      <input type="checkbox" class="accent-indigo-600" checked={config.clip !== null} onchange={(e) => (config.clip = e.currentTarget.checked ? 1 : null)} />
      Clip gradient norm to 1
    </label>
    <div class="flex items-center gap-2">
      <label for="seed" class="text-xs font-medium text-slate-700 dark:text-slate-300">Seed</label>
      <input id="seed" type="number" min="0" class="{ui.field} w-24 font-mono" value={config.seed} onchange={(e) => (config.seed = Math.max(0, Math.floor(Number(e.currentTarget.value) || 0)))} />
      <button type="button" class="{ui.button} h-8 px-2" onclick={newSeed} title="New random seed (new data and starting weights)">
        <Icon name="shuffle" size={14} /><span class="sr-only">New seed</span>
      </button>
    </div>
  </div>
</section>
