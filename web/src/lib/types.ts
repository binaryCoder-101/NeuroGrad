// Shapes of the JSON that neurograd.web_api returns. Keep in sync with web_api.py / viz.py.

/** Finite numbers arrive as numbers; inf/nan arrive as strings. */
export type Num = number | string;

export type NodeKind = "input" | "constant" | "op";

export interface GraphNode {
  id: string;
  label: string;
  data: Num;
  grad: Num;
  op: string;
  kind: NodeKind;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  slot: number;
}

export interface Graph {
  nodes: GraphNode[];
  edges: GraphEdge[];
  output: string;
}

export interface Update {
  id: string;
  label: string;
  formula: string;
  local: Num;
  contribution: Num;
  before: Num;
  after: Num;
}

export interface Frame {
  node: string;
  kind: "seed" | "chain";
  op?: string;
  rule: string;
  out_grad: Num;
  updates: Update[];
}

export interface InputInfo {
  name: string;
  id: string;
  value: number;
  grad: number;
}

export interface BuildResult {
  graph: Graph;
  frames: Frame[];
  inputs: InputInfo[];
}

// ---- training mode (neurograd/training.py) -------------------------------------------

export interface TrainingConfig {
  dataset: "moons" | "circles" | "xor" | "spiral";
  n_classes: number;
  n_samples: number;
  noise: number;
  hidden: number[];
  activation: "tanh" | "relu" | "sigmoid";
  init: "default" | "xavier" | "he" | "too_small" | "too_large";
  loss: "cross_entropy" | "bce" | "hinge";
  optimizer: "sgd" | "momentum" | "adam";
  lr: number;
  batch_size: number | null;
  clip: number | null;
  seed: number;
}

/** null loss/accuracy/grad_norm means not finite (or not measured yet). */
export interface Metrics {
  step: number;
  loss: number | null;
  accuracy: number | null;
  grad_norm: number | null;
  diverged: boolean;
}

/** [xmin, xmax, ymin, ymax] */
export type Extent = [number, number, number, number];

export interface TrainingSession {
  config: TrainingConfig;
  n_params: number;
  classes: number;
  points: [number, number][];
  labels: number[];
  extent: Extent;
  metrics: Metrics;
}

/**
 * `probs` is base64: one byte per probability (p × 255), `classes` bytes per cell,
 * row-major with the top row (largest y) first.
 */
export interface Boundary {
  resolution: number;
  classes: number;
  extent: Extent;
  probs: string;
}

export interface ApiError {
  kind: "expression" | "config" | "internal" | "worker";
  message: string;
  line?: number | null;
  col?: number | null;
}
