// Main-thread side of the worker: starts it, exposes its loading state, and turns
// requests into promises.

import type { ApiError } from "./types";
import { LOAD_NUMPY } from "./protocol";
import type { WorkerMessage, WorkerRequest } from "./worker";

export const runtime = $state({
  status: "loading" as "loading" | "ready" | "failed",
  stage: "runtime" as "runtime" | "package",
  version: "",
  python: "",
  error: "",
  numpy: "idle" as "idle" | "loading" | "ready" | "failed",
  numpyError: "",
});

export class PythonError extends Error {
  constructor(public detail: ApiError) {
    super(detail.message);
  }
}

let worker: Worker | null = null;
let nextId = 0;
const pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: unknown) => void }>();

export function startRuntime() {
  if (worker) return;
  worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  worker.onmessage = (event: MessageEvent<WorkerMessage>) => {
    const msg = event.data;
    if (msg.type === "progress") {
      runtime.stage = msg.stage;
    } else if (msg.type === "ready") {
      runtime.status = "ready";
      runtime.version = msg.version;
      runtime.python = msg.python;
    } else if (msg.type === "failed") {
      runtime.status = "failed";
      runtime.error = msg.message;
    } else {
      const request = pending.get(msg.id);
      if (!request) return;
      pending.delete(msg.id);
      const reply = JSON.parse(msg.payload);
      if (reply.ok) request.resolve(reply.result);
      else request.reject(new PythonError(reply.error));
    }
  };
  worker.onerror = (event) => {
    runtime.status = "failed";
    runtime.error = event.message || "The Python worker crashed.";
  };
}

/** Call ``neurograd.web_api.<fn>(**args)`` in the worker. Rejects with PythonError. */
export function call<T>(fn: string, args: Record<string, unknown> = {}): Promise<T> {
  if (!worker) throw new Error("startRuntime() has not been called");
  const id = nextId++;
  const request: WorkerRequest = { id, fn, args };
  return new Promise<T>((resolve, reject) => {
    pending.set(id, { resolve: resolve as (v: unknown) => void, reject });
    worker!.postMessage(request);
  });
}

/** Install NumPy in the worker, once. Training mode calls this when it opens. */
export async function ensureNumpy() {
  if (runtime.numpy === "ready" || runtime.numpy === "loading") return;
  runtime.numpy = "loading";
  try {
    await call(LOAD_NUMPY);
    runtime.numpy = "ready";
  } catch (err) {
    runtime.numpy = "failed";
    runtime.numpyError = asApiError(err).message;
  }
}

export function asApiError(err: unknown): ApiError {
  if (err instanceof PythonError) return err.detail;
  return { kind: "worker", message: err instanceof Error ? err.message : String(err) };
}
