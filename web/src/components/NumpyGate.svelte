<script lang="ts">
  // Loads NumPy into the worker the first time a tensor-engine mode opens, and shows
  // the mode only once it's there.
  import type { Snippet } from "svelte";
  import { ensureNumpy, runtime } from "../lib/bridge.svelte";
  import { ui } from "../lib/training";

  let { children }: { children: Snippet } = $props();
  ensureNumpy();
</script>

{#if runtime.numpy === "ready"}
  {@render children()}
{:else}
  <div class="flex flex-1 items-center justify-center p-6 lg:h-full">
    <div class="w-full max-w-md rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-7 shadow-sm">
      {#if runtime.numpy === "failed"}
        <h2 class="text-lg font-semibold text-slate-900 dark:text-slate-100">NumPy couldn't load</h2>
        <pre class="mt-3 overflow-x-auto rounded-lg bg-rose-50 dark:bg-rose-950/60 p-3 text-xs text-rose-800 dark:text-rose-300">{runtime.numpyError}</pre>
        <button type="button" class="{ui.primary} mt-4" onclick={() => ((runtime.numpy = "idle"), ensureNumpy())}>Try again</button>
      {:else}
        <div class="flex items-center gap-3">
          <span class="h-5 w-5 animate-spin rounded-full border-2 border-indigo-200 dark:border-indigo-900 border-t-indigo-600"></span>
          <h2 class="font-semibold text-slate-900 dark:text-slate-100">Loading NumPy…</h2>
        </div>
        <p class="mt-2 text-sm text-slate-600 dark:text-slate-400">
          This mode runs NeuroGrad's tensor engine, which works on whole NumPy arrays at once. NumPy is
          loaded the first time you need it.
        </p>
      {/if}
    </div>
  </div>
{/if}
