import type { Num } from "./types";

/** Fixed 4 decimals for everyday numbers, exponent form for very large or tiny ones. */
export function fmt(x: Num, digits = 4): string {
  if (typeof x === "string") return x === "inf" ? "∞" : x === "-inf" ? "−∞" : "NaN";
  if (x === 0) return (0).toFixed(digits); // also turns -0 into 0
  const a = Math.abs(x);
  if (a >= 1e5 || a < 1e-4) return x.toExponential(2);
  return x.toFixed(digits);
}

/** How an operation is drawn in the graph's small op nodes. */
export function opSymbol(op: string): string {
  if (op === "*") return "×";
  if (op.startsWith("**")) return `^${op.slice(2)}`;
  return op;
}

/** Plain-English name of an operation, for the explanation panel. */
export function opName(op: string): string {
  if (op === "+") return "addition";
  if (op === "*") return "multiplication";
  if (op.startsWith("**")) return `power ${op.slice(2)}`;
  return op;
}

/** ``x.grad`` for simple names, ``(a * b).grad`` for compound ones, so it reads unambiguously. */
export function gradOf(label: string, max = 24): string {
  const short = truncate(label, max);
  return /^[A-Za-z0-9_.]+$/.test(label) ? `${short}.grad` : `(${short}).grad`;
}

export function truncate(s: string, max: number): string {
  return s.length > max ? `${s.slice(0, max - 1)}…` : s;
}
