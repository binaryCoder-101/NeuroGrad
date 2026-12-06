<script lang="ts">
  import type { Core, ElementDefinition, StylesheetJson } from "cytoscape";
  import { onMount } from "svelte";
  import cytoscape from "../lib/cytoscape";
  import { fmt, opSymbol, truncate } from "../lib/format";
  import { theme } from "../lib/theme.svelte";
  import type { Frame, Graph, GraphNode, Num } from "../lib/types";

  interface Props {
    graph: Graph;
    grads: Record<string, Num>;
    frame: Frame | null;
    stale: boolean;
  }
  let { graph, grads, frame, stale }: Props = $props();

  let container: HTMLDivElement;
  let cy: Core | null = null;
  let shownStructure = "";

  const MONO = 'ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace';
  const CHAR_WIDTH = 7.4; // px per character at font-size 12 in a monospace font

  // Resting nodes get firm borders and near-black text so the graph reads crisply
  // even when nothing is highlighted; highlight colors stay the most saturated.
  const PALETTES = {
    light: {
      node: "#ffffff", nodeBorder: "#94a3b8", text: "#0f172a",
      input: "#f1f5f9", inputBorder: "#475569",
      constant: "#f8fafc", constantBorder: "#94a3b8", constantText: "#475569",
      output: "#4f46e5", hasGrad: "#e0e7ff",
      op: "#cbd5e1", opText: "#1e293b",
      updated: "#d1fae5", updatedBorder: "#059669",
      current: "#fef3c7", currentBorder: "#d97706",
      edge: "#94a3b8", activeEdge: "#d97706",
    },
    dark: {
      node: "#0f172a", nodeBorder: "#64748b", text: "#f1f5f9",
      input: "#1e293b", inputBorder: "#94a3b8",
      constant: "#0f172a", constantBorder: "#475569", constantText: "#94a3b8",
      output: "#818cf8", hasGrad: "#1e1b4b",
      op: "#334155", opText: "#f1f5f9",
      updated: "#064e3b", updatedBorder: "#34d399",
      current: "#451a03", currentBorder: "#fbbf24",
      edge: "#64748b", activeEdge: "#fbbf24",
    },
  };

  function buildStyle(dark: boolean): StylesheetJson {
    const c = dark ? PALETTES.dark : PALETTES.light;
    return [
      {
        selector: "node",
        style: {
          shape: "round-rectangle",
          width: "data(width)",
          height: 62,
          "background-color": c.node,
          "border-width": 1.5,
          "border-color": c.nodeBorder,
          label: "data(label)",
          "text-wrap": "wrap",
          "text-valign": "center",
          "text-halign": "center",
          "text-justification": "left",
          "line-height": 1.4,
          "font-family": MONO,
          "font-size": 12,
          "font-weight": 500,
          color: c.text,
          "transition-property": "background-color, border-color, border-width",
          "transition-duration": 180,
        },
      },
      { selector: "node.input", style: { "background-color": c.input, "border-color": c.inputBorder } },
      {
        selector: "node.constant",
        style: {
          "border-style": "dashed",
          "background-color": c.constant,
          "border-color": c.constantBorder,
          color: c.constantText,
        },
      },
      { selector: "node.output", style: { "border-color": c.output, "border-width": 2.5 } },
      { selector: "node.has-grad", style: { "background-color": c.hasGrad } },
      {
        selector: "node.opnode",
        style: {
          height: 26,
          "background-color": c.op,
          "border-width": 0,
          "font-weight": "bold",
          "text-justification": "center",
          color: c.opText,
        },
      },
      {
        selector: "node.updated",
        style: { "background-color": c.updated, "border-color": c.updatedBorder, "border-width": 2.5 },
      },
      {
        selector: "node.current",
        style: { "background-color": c.current, "border-color": c.currentBorder, "border-width": 3 },
      },
      {
        selector: "edge",
        style: {
          width: 1.75,
          "line-color": c.edge,
          "target-arrow-color": c.edge,
          "target-arrow-shape": "triangle",
          "arrow-scale": 0.85,
          "curve-style": "bezier",
        },
      },
      {
        selector: "edge.active",
        style: { width: 2.75, "line-color": c.activeEdge, "target-arrow-color": c.activeEdge },
      },
    ];
  }

  function structureKey(g: Graph) {
    return JSON.stringify([
      g.nodes.map((n) => [n.id, n.label, n.op, n.kind]),
      g.edges.map((e) => [e.source, e.target]),
    ]);
  }

  function valueLabel(n: GraphNode, grad: Num) {
    return `${truncate(n.label, 24)}\ndata ${fmt(n.data)}\ngrad ${fmt(grad)}`;
  }

  function widthFor(label: string, min: number) {
    const longest = Math.max(...label.split("\n").map((line) => line.length));
    return Math.max(min, Math.ceil(longest * CHAR_WIDTH) + 22);
  }

  function elements(g: Graph): ElementDefinition[] {
    const els: ElementDefinition[] = [];
    for (const n of g.nodes) {
      const label = valueLabel(n, 0);
      const classes = [n.kind, n.id === g.output ? "output" : ""].join(" ");
      els.push({ group: "nodes", data: { id: n.id, label, width: widthFor(label, 104) }, classes });
      if (n.op) {
        const symbol = opSymbol(n.op);
        els.push({
          group: "nodes",
          data: { id: `${n.id}:op`, label: symbol, width: widthFor(symbol, 26) - 8 },
          classes: "opnode",
        });
        els.push({ group: "edges", data: { id: `${n.id}:out`, source: `${n.id}:op`, target: n.id } });
      }
    }
    for (const e of g.edges) {
      els.push({ group: "edges", data: { id: e.id, source: e.source, target: `${e.target}:op` } });
    }
    return els;
  }

  export function fit() {
    cy?.animate({ fit: { eles: cy.elements(), padding: 28 } }, { duration: 200 });
  }

  onMount(() => {
    cy = cytoscape({
      container,
      style: buildStyle(theme.dark),
      minZoom: 0.25,
      maxZoom: 1.6, // keeps tiny graphs from fitting at a huge size
      boxSelectionEnabled: false,
      autounselectify: true,
    });
    const observer = new ResizeObserver(() => cy?.resize());
    observer.observe(container);
    return () => {
      observer.disconnect();
      cy?.destroy();
      cy = null;
    };
  });

  // Restyle in place when the theme changes (no re-layout).
  $effect(() => {
    const dark = theme.dark;
    cy?.style(buildStyle(dark));
  });

  $effect(() => {
    // Read every reactive input up front so the effect re-runs when any changes.
    const g = graph;
    const currentGrads = grads;
    const f = frame;
    if (!cy) return;
    const c = cy;

    const key = structureKey(g);
    const relayout = key !== shownStructure;
    if (relayout) {
      c.elements().remove();
      c.add(elements(g));
      shownStructure = key;
    }

    c.batch(() => {
      for (const n of g.nodes) {
        const label = valueLabel(n, currentGrads[n.id] ?? 0);
        const el = c.getElementById(n.id);
        el.data({ label, width: widthFor(label, 104) });
        el.toggleClass("has-grad", n.id in currentGrads);
      }
      c.elements().removeClass("current updated active");
      if (f) {
        c.getElementById(f.node).addClass("current");
        if (f.kind === "chain") {
          c.getElementById(`${f.node}:op`).addClass("current");
          c.edges(`[target = "${f.node}:op"]`).addClass("active");
          for (const u of f.updates) c.getElementById(u.id).addClass("updated");
        }
      }
    });

    if (relayout) {
      c.layout({
        name: "dagre",
        rankDir: "LR",
        nodeSep: 16,
        rankSep: 42,
        edgeSep: 8,
        fit: true,
        padding: 28,
      } as cytoscape.LayoutOptions).run();
    }
  });
</script>

<div class="relative h-full w-full">
  <div
    bind:this={container}
    class="h-full w-full transition-opacity duration-200"
    class:opacity-40={stale}
    role="img"
    aria-label="Computation graph"
  ></div>
  <button
    type="button"
    onclick={fit}
    class="absolute right-3 top-3 rounded-md border border-slate-200 dark:border-slate-700 bg-white/90 dark:bg-slate-900/90 px-2.5 py-1 text-xs font-medium text-slate-600 dark:text-slate-400 shadow-sm hover:bg-white dark:hover:bg-slate-900 hover:text-slate-900 dark:hover:text-slate-100"
  >
    Fit to view
  </button>
</div>
