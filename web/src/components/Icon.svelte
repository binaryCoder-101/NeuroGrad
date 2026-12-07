<script lang="ts">
  // Inline SVG icons, so controls never depend on which symbol fonts a system has.
  const PATHS = {
    reset: "M3 12a9 9 0 1 0 3-6.7M3 4v5h5",
    back: "M15 18l-6-6 6-6",
    forward: "M9 18l6-6-6-6",
    play: "M7 5v14l11-7z",
    pause: "M8 5v14M16 5v14",
    end: "M6 18l8.5-6L6 6zM18 6v12",
    replay: "M3 12a9 9 0 1 0 3-6.7M3 4v5h5",
    external: "M14 4h6v6M20 4l-9 9M19 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5",
    arrow: "M5 12h14M13 6l6 6-6 6",
    sun: "M12 4V2M12 22v-2M4 12H2M22 12h-2M5.6 5.6 4.2 4.2M19.8 19.8l-1.4-1.4M5.6 18.4l-1.4 1.4M19.8 4.2l-1.4 1.4M12 7a5 5 0 1 0 0 10 5 5 0 0 0 0-10z",
    moon: "M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z",
    check: "M20 6 9 17l-5-5",
    flag: "M4 22V4M4 4h13l-2 4 2 4H4",
    shuffle:"M16 3h5v5M4 20 21 3M21 16v5h-5M15 15l6 6M4 4l5 5",
    alert: "M12 9v4M12 17h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z",
  } as const;

  interface Props {
    name: keyof typeof PATHS;
    size?: number;
    filled?: boolean;
  }
  let { name, size = 16, filled = false }: Props = $props();
</script>

<svg
  width={size}
  height={size}
  viewBox="0 0 24 24"
  fill={filled ? "currentColor" : "none"}
  stroke="currentColor"
  stroke-width="2"
  stroke-linecap="round"
  stroke-linejoin="round"
  aria-hidden="true"
  class="inline-block shrink-0"
>
  <path d={PATHS[name]} />
</svg>
