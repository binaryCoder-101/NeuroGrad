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

export interface ApiError {
  kind: "expression" | "internal" | "worker";
  message: string;
  line?: number | null;
  col?: number | null;
}
