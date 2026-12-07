<script lang="ts">
  // Train/Pause, Step and Reset, with a row of live numbers beside them.
  import type { Snippet } from "svelte";
  import { ui } from "../lib/training";
  import Icon from "./Icon.svelte";

  interface Props {
    running: boolean;
    disabled: boolean;
    verb: string; // "Train" or "Race"
    ontoggle: () => void;
    onstep: () => void;
    onreset: () => void;
    children: Snippet;
  }
  let { running, disabled, verb, ontoggle, onstep, onreset, children }: Props = $props();
</script>

<div class="flex flex-wrap items-center gap-x-6 gap-y-3 border-b border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-5 py-3">
  <div class="flex items-center gap-2">
    <button type="button" class="{ui.primary} w-24" onclick={ontoggle} {disabled} title="{verb} / pause (Space)">
      {#if running}<Icon name="pause" /> Pause{:else}<Icon name="play" filled /> {verb}{/if}
    </button>
    <button type="button" class={ui.button} onclick={onstep} {disabled} title="One optimizer step (→)">
      Step <Icon name="forward" />
    </button>
    <button type="button" class={ui.button} onclick={onreset} title="New network, same settings">
      <Icon name="reset" /> Reset
    </button>
  </div>
  <dl class="flex flex-wrap gap-x-6 gap-y-1 text-sm">
    {@render children()}
  </dl>
</div>
