<script lang="ts">
  import { runtime } from "../lib/bridge.svelte";

  const STAGES = [
    { id: "runtime", label: "Downloading the Python runtime (Pyodide)" },
    { id: "package", label: "Installing NeuroGrad" },
  ] as const;
  const current = $derived(STAGES.findIndex((s) => s.id === runtime.stage));
</script>

<div class="flex flex-1 items-center justify-center p-6 lg:h-full">
  <div class="w-full max-w-md rounded-2xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-7 shadow-sm">
    {#if runtime.status === "failed"}
      <h2 class="text-lg font-semibold text-slate-900 dark:text-slate-100">Python couldn't start</h2>
      <p class="mt-2 text-sm text-slate-600 dark:text-slate-400">
        The playground runs Python in your browser, and loading it failed:
      </p>
      <pre class="mt-3 overflow-x-auto rounded-lg bg-rose-50 dark:bg-rose-950/60 p-3 text-xs text-rose-800 dark:text-rose-300">{runtime.error}</pre>
      <button
        type="button"
        class="mt-4 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700"
        onclick={() => location.reload()}
      >
        Try again
      </button>
    {:else}
      <h2 class="text-lg font-semibold text-slate-900 dark:text-slate-100">Starting Python in your browser</h2>
      <p class="mt-1 text-sm text-slate-600 dark:text-slate-400">
        Everything runs locally: the autograd engine is real Python, compiled to WebAssembly. No server
        involved.
      </p>
      <ol class="mt-5 space-y-3">
        {#each STAGES as stage, i (stage.id)}
          <li class="flex items-center gap-3 text-sm">
            {#if i < current}
              <span class="flex h-5 w-5 items-center justify-center rounded-full bg-emerald-500 text-[11px] text-white">✓</span>
              <span class="text-slate-500 dark:text-slate-400">{stage.label}</span>
            {:else if i === current}
              <span class="h-5 w-5 animate-spin rounded-full border-2 border-indigo-200 dark:border-indigo-900 border-t-indigo-600"></span>
              <span class="font-medium text-slate-900 dark:text-slate-100">{stage.label}…</span>
            {:else}
              <span class="h-5 w-5 rounded-full border-2 border-slate-200 dark:border-slate-700"></span>
              <span class="text-slate-400 dark:text-slate-500">{stage.label}</span>
            {/if}
          </li>
        {/each}
      </ol>
      <p class="mt-5 text-xs text-slate-400 dark:text-slate-500">The first visit takes a few seconds; later visits load from cache.</p>
    {/if}
  </div>
</div>
