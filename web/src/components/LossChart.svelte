<script lang="ts">
  // Loss (left axis) and accuracy (right axis) against training step, on a canvas.
  // The parent appends to plain arrays and bumps `revision`, so long runs don't
  // turn thousands of points into reactive state.
  import { theme } from "../lib/theme.svelte";

  interface Props {
    steps: number[];
    losses: (number | null)[];
    accuracies: (number | null)[]; // percent
    revision: number;
  }
  let { steps, losses, accuracies, revision }: Props = $props();

  const LOSS = "#6366f1"; // indigo-500
  const ACCURACY = "#10b981"; // emerald-500
  const PAD = { left: 46, right: 42, top: 10, bottom: 24 };

  let canvas: HTMLCanvasElement | undefined = $state();
  let width = $state(0);
  let height = $state(0);
  let hover = $state<number | null>(null); // index into the arrays

  /** About `count` round tick values (1, 2 or 5 times a power of ten), the last one ≥ max. */
  function ticks(max: number, count: number): number[] {
    if (!(max > 0)) return [0, 1];
    const raw = max / count;
    const mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw)!;
    const out = [0];
    while (out.at(-1)! < max - step * 1e-9) out.push(+(out.length * step).toPrecision(12));
    return out;
  }

  /**
   * Top of the loss axis. Normally the loss is highest at the start, so the axis runs
   * up to the starting loss. If a too-high learning rate makes it spike far above
   * that for a few steps, scaling to the spike would flatten everything else, so
   * the axis stops at the 98th percentile and the spike runs off the top.
   */
  function lossScale(values: (number | null)[]): number {
    const finite = values.filter((v): v is number => v !== null);
    if (finite.length === 0) return 1;
    const first = finite[0];
    const max = Math.max(...finite);
    if (max <= 3 * first || finite.length < 50) return max;
    const sorted = [...finite].sort((a, b) => a - b);
    return Math.max(first, sorted[Math.floor(0.98 * (sorted.length - 1))]);
  }

  const label = (v: number) => (v === 0 ? "0" : Math.abs(v) >= 1e4 ? v.toExponential(0) : +v.toPrecision(3) + "");

  $effect(() => {
    void revision;
    if (!canvas || width === 0 || height === 0) return;
    const dark = theme.dark;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const text = dark ? "#94a3b8" : "#64748b"; // slate-400 / slate-500
    const grid = dark ? "rgba(51,65,85,0.55)" : "rgba(226,232,240,1)";
    const plotW = width - PAD.left - PAD.right;
    const plotH = height - PAD.top - PAD.bottom;
    if (plotW <= 0 || plotH <= 0) return;

    const maxStep = Math.max(1, steps.at(-1) ?? 1);
    const lossTicks = ticks(lossScale(losses) || 1, 4);
    const lossTop = lossTicks.at(-1)!;
    const stepTicks = ticks(maxStep, Math.max(2, Math.floor(plotW / 90)));

    const x = (s: number) => PAD.left + (s / maxStep) * plotW;
    const yLoss = (v: number) => PAD.top + plotH * (1 - v / lossTop);
    const yAcc = (v: number) => PAD.top + plotH * (1 - v / 100);

    ctx.font = "11px Inter, ui-sans-serif, system-ui, sans-serif";
    ctx.lineWidth = 1;
    ctx.strokeStyle = grid;
    ctx.fillStyle = text;

    // Horizontal grid follows the loss axis; accuracy is labelled on the right.
    ctx.textBaseline = "middle";
    for (const v of lossTicks) {
      const y = Math.round(yLoss(v)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(PAD.left, y);
      ctx.lineTo(PAD.left + plotW, y);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(label(v), PAD.left - 6, y);
    }
    ctx.textAlign = "left";
    for (const v of [0, 25, 50, 75, 100]) ctx.fillText(`${v}%`, PAD.left + plotW + 6, yAcc(v));

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const s of stepTicks) {
      if (s > maxStep) continue;
      ctx.fillText(label(s), x(s), PAD.top + plotH + 6);
    }

    function line(values: (number | null)[], y: (v: number) => number, color: string) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.lineJoin = "round";
      ctx.beginPath();
      let pen = false;
      for (let i = 0; i < steps.length; i++) {
        const v = values[i];
        if (v === null) {
          pen = false; // a gap where the value wasn't finite
          continue;
        }
        if (pen) ctx.lineTo(x(steps[i]), y(v));
        else ctx.moveTo(x(steps[i]), y(v));
        pen = true;
      }
      ctx.stroke();
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(PAD.left, PAD.top - 2, plotW, plotH + 4);
    ctx.clip();
    line(accuracies, yAcc, ACCURACY);
    line(losses, yLoss, LOSS);
    ctx.restore();

    if (hover !== null && hover < steps.length) {
      const hx = Math.round(x(steps[hover])) + 0.5;
      ctx.strokeStyle = text;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, PAD.top);
      ctx.lineTo(hx, PAD.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
      for (const [v, y, color] of [
        [losses[hover], yLoss, LOSS],
        [accuracies[hover], yAcc, ACCURACY],
      ] as const) {
        if (v === null) continue;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(hx, y(v), 3.5, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
  });

  function onpointermove(event: PointerEvent) {
    if (steps.length < 2) return;
    const rect = canvas!.getBoundingClientRect();
    const maxStep = Math.max(1, steps.at(-1)!);
    const s = ((event.clientX - rect.left - PAD.left) / (width - PAD.left - PAD.right)) * maxStep;
    // Binary search for the nearest recorded step.
    let lo = 0;
    let hi = steps.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (steps[mid] < s) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0 && Math.abs(steps[lo - 1] - s) < Math.abs(steps[lo] - s)) lo--;
    hover = lo;
  }

  // The arrays grow without notifying anyone, so anything derived from them reads `revision`.
  const empty = $derived((void revision, steps.length <= 1));

  const tip = $derived.by(() => {
    void revision;
    if (hover === null || hover >= steps.length) return null;
    const l = losses[hover];
    const a = accuracies[hover];
    return {
      left: Math.min(width - 150, Math.max(0, PAD.left + 8)),
      text: `step ${steps[hover].toLocaleString()} · loss ${l === null ? "—" : l.toFixed(3)} · ${a === null ? "—" : a.toFixed(1) + "%"}`,
    };
  });
</script>

<!-- The canvas is absolutely positioned so its own size never feeds back into the measured size. -->
<div
  class="relative h-full w-full"
  bind:clientWidth={width}
  bind:clientHeight={height}
  role="img"
  aria-label="Training loss and accuracy over steps"
>
  <canvas
    bind:this={canvas}
    class="absolute inset-0"
    style="width: {width}px; height: {height}px"
    {onpointermove}
    onpointerleave={() => (hover = null)}
  ></canvas>
  {#if tip}
    <div class="pointer-events-none absolute top-1 rounded-md bg-slate-900/90 dark:bg-slate-700/95 px-2 py-1 font-mono text-[11px] text-white tabular-nums" style:left="{tip.left}px">
      {tip.text}
    </div>
  {/if}
  {#if empty}
    <div class="absolute inset-0 flex items-center justify-center text-sm text-slate-400 dark:text-slate-500">
      Press <span class="mx-1 font-medium text-slate-600 dark:text-slate-300">Train</span> to start
    </div>
  {/if}
</div>
