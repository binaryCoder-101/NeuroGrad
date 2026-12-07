<script lang="ts" generics="T extends string | number">
  // A row of mutually exclusive buttons (a segmented control).
  interface Option {
    value: T;
    label: string;
    title?: string;
    disabled?: boolean;
  }
  interface Props {
    options: Option[];
    value: T;
    label: string;
    onchange: (value: T) => void;
  }
  let { options, value, label, onchange }: Props = $props();
</script>

<div class="flex gap-0.5 rounded-lg bg-slate-100 dark:bg-slate-800 p-0.5" role="radiogroup" aria-label={label}>
  {#each options as option (option.value)}
    <button
      type="button"
      role="radio"
      aria-checked={value === option.value}
      disabled={option.disabled}
      title={option.title}
      onclick={() => onchange(option.value)}
      class="flex-auto whitespace-nowrap rounded-md px-1.5 py-1 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-40 {value === option.value
        ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-sm'
        : 'text-slate-600 dark:text-slate-400 enabled:hover:text-slate-900 dark:enabled:hover:text-slate-100'}"
    >
      {option.label}
    </button>
  {/each}
</div>
