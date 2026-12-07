// Shared by the worker and the main thread. (The main thread must never import a
// value from worker.ts itself, or the worker's startup code would run there too.)

/** Not a Python function: asks the worker to install NumPy (needed by the tensor engine). */
export const LOAD_NUMPY = "__load_numpy__";
