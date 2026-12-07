<script lang="ts">
  // The network's decision boundary: each grid cell is coloured by the predicted class
  // probabilities (more saturated = more confident), with the training data on top.
  import { CLASS_COLORS } from "../lib/classes";
  import { theme } from "../lib/theme.svelte";
  import type { Boundary, Extent } from "../lib/types";

  interface Props {
    boundary: Boundary | null;
    points: [number, number][];
    labels: number[];
    extent: Extent;
  }
  let { boundary, points, labels, extent }: Props = $props();

  let canvas: HTMLCanvasElement | undefined = $state();
  let width = $state(0);
  let height = $state(0);
  const size = $derived(Math.max(0, Math.floor(Math.min(width, height))));

  const BACKGROUND = { light: [248, 250, 252], dark: [2, 6, 23] }; // slate-50 / slate-950

  /** One pixel per grid cell; the browser's smoothing turns it into a soft field. */
  function field(b: Boundary, bg: number[]): HTMLCanvasElement {
    const { resolution: n, classes: c } = b;
    const bytes = atob(b.probs);
    const probs = new Float32Array(bytes.length);
    for (let i = 0; i < bytes.length; i++) probs[i] = bytes.charCodeAt(i) / 255;
    const off = document.createElement("canvas");
    off.width = off.height = n;
    const ctx = off.getContext("2d")!;
    const image = ctx.createImageData(n, n);
    const chance = 1 / c;
    for (let cell = 0; cell < n * n; cell++) {
      let r = 0, g = 0, bl = 0, max = 0;
      for (let k = 0; k < c; k++) {
        const p = probs[cell * c + k];
        const col = CLASS_COLORS[k % CLASS_COLORS.length];
        r += p * col[0];
        g += p * col[1];
        bl += p * col[2];
        if (p > max) max = p;
      }
      const confidence = (max - chance) / (1 - chance);
      const a = 0.1 + 0.42 * confidence;
      const i = cell * 4;
      image.data[i] = bg[0] * (1 - a) + r * a;
      image.data[i + 1] = bg[1] * (1 - a) + g * a;
      image.data[i + 2] = bg[2] * (1 - a) + bl * a;
      image.data[i + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
    return off;
  }

  $effect(() => {
    if (!canvas || size === 0) return;
    const dark = theme.dark;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const bg = dark ? BACKGROUND.dark : BACKGROUND.light;
    ctx.fillStyle = `rgb(${bg.join(" ")})`;
    ctx.fillRect(0, 0, size, size);

    if (boundary) {
      // Grid values are samples at cell centres that include both edges, so pixel i
      // is centred on i * step: shift by half a step and let the canvas clip the rest.
      const step = size / (boundary.resolution - 1);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(field(boundary, bg), -step / 2, -step / 2, step * boundary.resolution, step * boundary.resolution);
    }

    const [x0, x1, y0, y1] = extent;
    const px = (x: number) => ((x - x0) / (x1 - x0)) * size;
    const py = (y: number) => ((y1 - y) / (y1 - y0)) * size;

    // Faint axes through the origin, for orientation.
    ctx.strokeStyle = dark ? "rgb(51 65 85 / 0.6)" : "rgb(148 163 184 / 0.45)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (x0 < 0 && x1 > 0) (ctx.moveTo(px(0), 0), ctx.lineTo(px(0), size));
    if (y0 < 0 && y1 > 0) (ctx.moveTo(0, py(0)), ctx.lineTo(size, py(0)));
    ctx.stroke();

    const radius = Math.max(2.5, Math.min(4.5, size / 120));
    ctx.lineWidth = 1.25;
    ctx.strokeStyle = dark ? "rgb(15 23 42)" : "rgb(255 255 255)";
    for (let i = 0; i < points.length; i++) {
      const col = CLASS_COLORS[labels[i] % CLASS_COLORS.length];
      ctx.fillStyle = `rgb(${col.join(" ")})`;
      ctx.beginPath();
      ctx.arc(px(points[i][0]), py(points[i][1]), radius, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    }
  });
</script>

<div
  class="flex h-full w-full items-center justify-center"
  bind:clientWidth={width}
  bind:clientHeight={height}
  role="img"
  aria-label="Decision boundary: the training points over the network's predicted class for every location"
>
  <canvas
    bind:this={canvas}
    style="width: {size}px; height: {size}px"
    class="rounded-xl ring-1 ring-slate-200 dark:ring-slate-800"
  ></canvas>
</div>
