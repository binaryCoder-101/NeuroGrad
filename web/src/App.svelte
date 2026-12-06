<script lang="ts">
  import ComingSoon from "./components/ComingSoon.svelte";
  import Icon from "./components/Icon.svelte";
  import LoadingScreen from "./components/LoadingScreen.svelte";
  import { runtime, startRuntime } from "./lib/bridge.svelte";
  import { theme, toggleTheme } from "./lib/theme.svelte";
  import ExpressionMode from "./modes/ExpressionMode.svelte";

  startRuntime();

  type Mode = "expression" | "training" | "race";
  let mode = $state<Mode>("expression");

  const MODES: { id: Mode; label: string; soon?: string }[] = [
    { id: "expression", label: "Expression" },
    { id: "training", label: "Training", soon: "v0.3" },
    { id: "race", label: "Optimizer race", soon: "v0.4" },
  ];
</script>

<!-- Desktop: fixed full-height app. Phones: the document scrolls normally. -->
<div class="flex min-h-full flex-col lg:h-full">
  <header class="flex flex-wrap items-center gap-x-6 gap-y-2 border-b border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-5 py-3">
    <div class="flex items-center gap-2.5">
      <span class="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 font-serif text-lg italic text-white">∂</span>
      <div class="leading-tight">
        <div class="font-semibold text-slate-900 dark:text-slate-100">NeuroGrad <span class="font-normal text-slate-500 dark:text-slate-400">Playground</span></div>
        <div class="text-xs text-slate-500 dark:text-slate-400">Watch backpropagation, one node at a time</div>
      </div>
    </div>

    <nav class="flex gap-1 rounded-lg bg-slate-100 dark:bg-slate-800 p-1" aria-label="Modes">
      {#each MODES as m (m.id)}
        <button
          type="button"
          onclick={() => (mode = m.id)}
          aria-current={mode === m.id ? "page" : undefined}
          class="rounded-md px-3 py-1.5 text-sm font-medium transition {mode === m.id
            ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-sm'
            : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'}"
        >
          {m.label}
          {#if m.soon}<span class="ml-1 hidden text-[10px] font-normal text-slate-400 dark:text-slate-500 sm:inline">soon</span>{/if}
        </button>
      {/each}
    </nav>

    <div class="ml-auto flex items-center gap-4 text-xs text-slate-500 dark:text-slate-400">
      {#if runtime.status === "ready"}
        <span class="hidden sm:inline">
          v{runtime.version} · Python {runtime.python} in your browser
        </span>
      {/if}
      <button
        type="button"
        onclick={toggleTheme}
        class="rounded-md p-1.5 text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-slate-100"
        aria-label={theme.dark ? "Switch to light theme" : "Switch to dark theme"}
        title={theme.dark ? "Light theme" : "Dark theme"}
      >
        <Icon name={theme.dark ? "sun" : "moon"} size={17} />
      </button>
      <a
        href="https://github.com/binaryCoder-101/NeuroGrad"
        target="_blank"
        rel="noreferrer"
        class="inline-flex items-center gap-1 font-medium text-slate-700 dark:text-slate-300 hover:text-slate-900 dark:hover:text-slate-100"
      >
        GitHub <Icon name="external" size={13} />
      </a>
    </div>
  </header>

  <main class="flex flex-1 flex-col lg:min-h-0 lg:overflow-hidden">
    {#if runtime.status !== "ready"}
      <LoadingScreen />
    {:else if mode === "expression"}
      <ExpressionMode />
    {:else if mode === "training"}
      <ComingSoon
        title="Training mode"
        version="v0.3"
        description="Train a small neural network on 2D datasets like moons and spirals, and watch its decision boundary and loss change live."
      />
    {:else}
      <ComingSoon
        title="Optimizer race"
        version="v0.4"
        description="SGD, Momentum and Adam train the same network side by side, so you can see why Adam is the default for training large models."
      />
    {/if}
  </main>
</div>
