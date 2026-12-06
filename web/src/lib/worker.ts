// Runs Pyodide (CPython compiled to WebAssembly) off the main thread, installs the
// neurograd wheel into it, and answers RPC calls by forwarding them to
// neurograd.web_api.dispatch. All math happens in Python; this file only moves strings.

const PYODIDE_VERSION = "314.0.8";
const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

interface Pyodide {
  runPython(code: string): unknown;
  unpackArchive(buffer: ArrayBuffer, format: string): void;
  pyimport(name: string): { dispatch(name: string, args: string): string };
}

export type WorkerRequest = { id: number; fn: string; args: Record<string, unknown> };

export type WorkerMessage =
  | { type: "progress"; stage: "runtime" | "package"; message: string }
  | { type: "ready"; version: string; python: string }
  | { type: "failed"; message: string }
  | { type: "reply"; id: number; payload: string };

const post = (msg: WorkerMessage) =>
  (self as unknown as { postMessage(m: WorkerMessage): void }).postMessage(msg);

let dispatch: ((fn: string, args: string) => string) | null = null;

async function init() {
  post({ type: "progress", stage: "runtime", message: "Downloading the Python runtime" });
  const { loadPyodide } = await import(/* @vite-ignore */ `${PYODIDE_URL}pyodide.mjs`);
  const pyodide: Pyodide = await loadPyodide({ indexURL: PYODIDE_URL });

  post({ type: "progress", stage: "package", message: "Installing NeuroGrad" });
  const base = new URL(import.meta.env.BASE_URL, self.location.origin);
  const manifest = await fetchOk(new URL("neurograd-wheel.json", base), { cache: "no-cache" });
  const { file } = (await manifest.json()) as { file: string };
  const wheel = await fetchOk(new URL(file, base));
  // The scalar engine needs nothing beyond the standard library, so the wheel is
  // unpacked directly instead of going through micropip (which would also fetch NumPy).
  pyodide.unpackArchive(await wheel.arrayBuffer(), "wheel");

  const api = pyodide.pyimport("neurograd.web_api");
  dispatch = (fn, args) => api.dispatch(fn, args);
  const version = JSON.parse(dispatch("version", "{}")).result.version as string;
  const python = pyodide.runPython("import sys; sys.version.split()[0]") as string;
  post({ type: "ready", version, python });
}

async function fetchOk(url: URL, init?: RequestInit) {
  const res = await fetch(url, init);
  if (!res.ok) throw new Error(`Could not load ${url.pathname} (HTTP ${res.status})`);
  return res;
}

const ready = init().catch((err: unknown) => {
  post({ type: "failed", message: err instanceof Error ? err.message : String(err) });
  throw err;
});

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const { id, fn, args } = event.data;
  try {
    await ready;
    post({ type: "reply", id, payload: dispatch!(fn, JSON.stringify(args)) });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    post({ type: "reply", id, payload: JSON.stringify({ ok: false, error: { kind: "worker", message } }) });
  }
};
