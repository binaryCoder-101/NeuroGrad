<script lang="ts">
  interface Props {
    title: string;
    version: string;
    description: string;
  }
  let { title, version, description }: Props = $props();
</script>

<div class="flex flex-1 items-center justify-center p-6 lg:h-full">
  <div class="max-w-md text-center">
    <span class="rounded-full bg-indigo-50 dark:bg-indigo-950/60 px-3 py-1 text-xs font-medium text-indigo-700 dark:text-indigo-300 ring-1 ring-indigo-200 dark:ring-indigo-800">
      Coming in {version}
    </span>
    <h2 class="mt-4 text-xl font-semibold text-slate-900 dark:text-slate-100">{title}</h2>
    <p class="mt-2 text-sm text-slate-600 dark:text-slate-400">{description}</p>
  </div>
</div>
