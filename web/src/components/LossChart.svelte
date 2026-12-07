<script lang="ts" module>
  export interface ChartLine {
    label: string;
    color: string;
    axis: "loss" | "acc"; // accuracy lines are in percent, on the right-hand axis
    values: (number | null)[];
    width?: number;
  }
</script>

<script lang="ts">
  // Training curves against step, drawn on a canvas. The parent appends to plain
  // arrays and bumps `revision`, so long runs don't turn thousands of points into
  // reactive state.
  import { theme } from "../lib/theme.svelte";

  interface Props {
    steps: number[];
    lines: ChartLine[];
    revision: number;
    log?: boolean; // logarithmic loss axis
    verb?: string; // the start button's name, for the empty state
  }
  let { steps, lines, revision, log = false, verb = "Train" }: Props = $props();

  let canvas: HTMLCanvasElement | undefined = $state();
  let width = $state(0);
  let height = $state(0);
  let hover = $state<number | null>(null); // index into `steps`

  const hasAcc = $derived(lines.some((l) => l.axis === "acc"));
  const pad = $derived({ left: 46, right: hasAcc ? 42 : 14, top: 10, bottom: 24 });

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
   * Top of a linear loss axis. Normally the loss is highest at the start, so the axis
   * runs up to the starting loss. If a too-high learning rate makes it spike far above
   * that for a few steps, scaling to the spike would flatten everything else, so the
   * axis stops at the 98th percentile and the spike runs off the top.
   */
  function linearTop(finite: number[], first: number): number {
    const max = Math.max(...finite);
    if (max <= 3 * first || finite.length < 50) return max;
    const sorted = [...finite].sort((a, b) => a - b);
    return Math.max(first, sorted[Math.floor(0.98 * (sorted.length - 1))]);
  }

  /** Maps a loss to y, plus the tick values to label. */
  function lossAxis(plotTop: number, plotH: number) {
    const loss = lines.filter((l) => l.axis === "loss");
    const finite = loss.flatMap((l) => l.values.filter((v): v is number => v !== null && (!log || v > 0)));
    if (log) {
      const lo = finite.length ? Math.floor(Math.log10(Math.min(...finite))) : -3;
      const hi = finite.length ? Math.ceil(Math.log10(Math.max(...finite))) : 1;
      const top = Math.max(hi, lo + 1);
      const bottom = Math.max(lo, top - 10);
      const tickValues = [];
      for (let e = bottom; e <= top; e++) tickValues.push(10 ** e);
      const y = (v: number) => plotTop + plotH * (1 - (Math.log10(v) - bottom) / (top - bottom));
      return { y, ticks: tickValues, ok: (v: number) => v > 0 };
    }
    const firsts = loss.map((l) => l.values.find((v) => v !== null)).filter((v): v is number => v != null);
    const lossTicks = ticks(finite.length ? linearTop(finite, Math.max(...firsts, 0)) : 1, 4);
    const top = lossTicks.at(-1)!;
    const y = (v: number) => plotTop + plotH * (1 - v / top);
    return { y, ticks: lossTicks, ok: () => true };
  }

  const label = (v: number) =>
    v === 0 ? "0" : Math.abs(v) >= 1e4 || Math.abs(v) < 1e-3 ? v.toExponential(0) : +v.toPrecision(3) + "";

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
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;
    if (plotW <= 0 || plotH <= 0) return;

    const maxStep = Math.max(1, steps.at(-1) ?? 1);
    const x = (s: number) => pad.left + (s / maxStep) * plotW;
    const loss = lossAxis(pad.top, plotH);
    const yAcc = (v: number) => pad.top + plotH * (1 - v / 100);

    ctx.font = "11px Inter, ui-sans-serif, system-ui, sans-serif";
    ctx.lineWidth = 1;
    ctx.strokeStyle = grid;
    ctx.fillStyle = text;

    // Horizontal grid follows the loss axis; accuracy is labelled on the right.
    ctx.textBaseline = "middle";
    for (const v of loss.ticks) {
      const y = Math.round(loss.y(v)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(label(v), pad.left - 6, y);
    }
    if (hasAcc) {
      ctx.textAlign = "left";
      for (const v of [0, 25, 50, 75, 100]) ctx.fillText(`${v}%`, pad.left + plotW + 6, yAcc(v));
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const s of ticks(maxStep, Math.max(2, Math.floor(plotW / 90)))) {
      if (s <= maxStep) ctx.fillText(label(s), x(s), pad.top + plotH + 6);
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top - 2, plotW, plotH + 4);
    ctx.clip();
    for (const line of lines) {
      const y = line.axis === "acc" ? yAcc : loss.y;
      const ok = line.axis === "acc" ? () => true : loss.ok;
      ctx.strokeStyle = line.color;
      ctx.lineWidth = line.width ?? 2;
      ctx.lineJoin = "round";
      ctx.beginPath();
      let pen = false;
      for (let i = 0; i < steps.length; i++) {
        const v = line.values[i];
        if (v == null || !ok(v)) {
          pen = false; // a gap where the value wasn't finite (or is 0 on a log axis)
          continue;
        }
        if (pen) ctx.lineTo(x(steps[i]), y(v));
        else ctx.moveTo(x(steps[i]), y(v));
        pen = true;
      }
      ctx.stroke();
    }
    ctx.restore();

    if (hover !== null && hover < steps.length) {
      const hx = Math.round(x(steps[hover])) + 0.5;
      ctx.strokeStyle = text;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, pad.top);
      ctx.lineTo(hx, pad.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
      for (const line of lines) {
        const v = line.values[hover];
        const ok = line.axis === "acc" || loss.ok(v ?? 0);
        if (v == null || !ok) continue;
        ctx.fillStyle = line.color;
        ctx.beginPath();
        ctx.arc(hx, (line.axis === "acc" ? yAcc : loss.y)(v), 3.5, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
  });

  function onpointermove(event: PointerEvent) {
    if (steps.length < 2) return;
    const rect = canvas!.getBoundingClientRect();
    const maxStep = Math.max(1, steps.at(-1)!);
    const s = ((event.clientX - rect.left - pad.left) / (width - pad.left - pad.right)) * maxStep;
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
    const i = hover;
    return {
      step: steps[i],
      rows: lines.map((l) => {
        const v = l.values[i];
        return { label: l.label, color: l.color, text: v == null ? "—" : l.axis === "acc" ? `${v.toFixed(1)}%` : v < 0.001 && v > 0 ? v.toExponential(1) : v.toFixed(3) };
      }),
    };
  });
</script>

<!-- The canvas is absolutely positioned so its own size never feeds back into the measured size. -->
<div
  class="relative h-full w-full"
  bind:clientWidth={width}
  bind:clientHeight={height}
  role="img"
  aria-label="Training curves over steps: {lines.map((l) => l.label).join(', ')}"
>
  <canvas
    bind:this={canvas}
    class="absolute inset-0"
    style="width: {width}px; height: {height}px"
    {onpointermove}
    onpointerleave={() => (hover = null)}
  ></canvas>
  {#if tip}
    <div class="pointer-events-none absolute top-1 rounded-md bg-slate-900/90 dark:bg-slate-700/95 px-2 py-1 font-mono text-[11px] text-white tabular-nums" style:left="{pad.left + 8}px">
      <div class="text-slate-300">step {tip.step.toLocaleString()}</div>
      {#each tip.rows as row (row.label)}
        <div class="flex items-center gap-1.5"><span class="h-2 w-2 rounded-full" style:background={row.color}></span>{row.label} {row.text}</div>
      {/each}
    </div>
  {/if}
  {#if empty}
    <div class="absolute inset-0 flex items-center justify-center text-sm text-slate-400 dark:text-slate-500">
      Press <span class="mx-1 font-medium text-slate-600 dark:text-slate-300">{verb}</span> to start
    </div>
  {/if}
</div>
