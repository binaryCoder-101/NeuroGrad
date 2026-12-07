# Where the time goes in a tiny network

NeuroGrad has two engines: a scalar one, where every number is a Python object, and a tensor one built on NumPy arrays. This benchmark times both against PyTorch, from a 47-parameter network up to a million parameters, and explains what each number is made of.

**Short version.** Up to a few thousand parameters and a batch of 32, a training step costs about the same in the NeuroGrad tensor engine and in PyTorch, around 140–240 µs. At that size the time goes to fixed costs per operation, not to arithmetic. As the arrays grow, PyTorch pulls ahead, by 3.3× on a million-parameter network at batch size 1. It wins on memory handling and threading rather than on raw matrix-multiply speed. The scalar engine is close to the others on the smallest network, then falls behind by more than 1,000× on larger ones. Part of that turned out to be Python's garbage collector.

![Time per training step against model size](training_step.png)

![Fixed cost of one tiny operation](per_op.png)

All numbers below come from [`bench/results/results.csv`](../../bench/results/results.csv). The machine and library versions are in [`environment.json`](../../bench/results/environment.json): an Intel i7-13700HX laptop under WSL2, Python 3.10, NumPy 2.2 with OpenBLAS, PyTorch 2.14 (CPU build), all in `float64`.

## What was measured

- **Per-op overhead:** one `a + b`, and one `a @ b` on 4×4 arrays. At this size the arithmetic takes nanoseconds, so whatever remains is fixed cost.
- **Training step:** `zero_grad`, forward pass, cross-entropy loss, backward pass and an SGD update, for an MLP `2 → h → h → 3` with tanh activations. Hidden width `h` runs from 4 to 1024, which is 47 to 1,055,747 parameters. Batch sizes are 1, 32 and 256.
- **Phase split:** the same step with a timestamp between each phase, at the smallest and the largest network.
- **One big matmul:** `(256 × 1024) @ (1024 × 1024)`, the largest multiplication in the biggest step. It compares the math libraries underneath directly.
- **The scalar engine with the garbage collector off**, to find out how much of its time the collector takes.

### Fairness rules

- **Same work.** Every engine starts from the same weights and the same batch. Before anything is timed, the script runs two steps in each engine and checks that the losses agree to within `1e-9`. Equal losses after the update mean the forward pass, the gradients and the update all match.
- **Same precision.** `float64` everywhere. That's what NeuroGrad uses, and what its tests compare against PyTorch.
- **Same threads.** The whole suite runs twice, each time in a fresh process.
  - **One thread:** `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` set to 1, plus `torch.set_num_threads(1)`.
  - **Default threads:** each library's own default, which here is 24 threads for NumPy's OpenBLAS and 12 for PyTorch.

  Thread counts have to be set before NumPy or PyTorch is imported, hence the separate processes.
- **Medians of repeated runs.** Each measurement is warmed up for at least 0.2 s. Then it's timed 30 times, and the median is reported. The 10th and 90th percentiles are in the CSV. Calls faster than about 2 ms are repeated inside each run, and the time per call is reported.
- **Engines take turns.** This CPU has fast and slow cores, and from inside WSL2 a program can't choose which one it runs on. So in the one-thread run the engines alternate, one timed run each per round. Every engine then sees the same mix of fast and slow moments. Alternating also pushes each engine's arrays out of the CPU cache, so every timed run starts with one untimed step to warm it back up, as it would be in a real training loop.
- **Except with default threads.** There, each engine gets its own uninterrupted block of runs. NumPy's and PyTorch's thread pools both keep their threads spinning for a while after each job. Alternating between the two libraries made the pools fight over the cores, and some steps took **100× longer**, so that version measured contention, not the engines.
- **The garbage collector stays on.** Real training loops run with it on. It is switched off only in the experiment that measures its cost.
- **PyTorch runs in eager mode with its defaults:** no `torch.compile`, no hand tuning.

### How much to trust a difference

Repeated runs on this machine differ by up to about 25%. For example, PyTorch's smallest step measured between 141 and 177 µs over four runs of the command while it was being written. **Read a gap under about 10% as a tie.** For the same reason, the crossover lines in the chart mark where PyTorch is at least 10% faster, not merely faster.

## 1. The fixed cost of one operation

One-thread medians:

| Operation | Engine | Time | What the time is made of |
|---|---|---:|---|
| `a + b` | Python floats | 0.03 µs | One bytecode instruction |
| `a + b` | NumPy arrays, no autograd | 0.26 µs | NumPy's machinery for dispatching an operation and allocating the result array |
| `a + b` | NeuroGrad `Value` | 0.90 µs | A new Python object, a set of its parents, and a closure for its backward step |
| `a + b` | NeuroGrad `Tensor` | 2.77 µs | The NumPy add, then wrapping it: copy the result, allocate a zero gradient, record the graph node and its backward closure |
| `a + b` | PyTorch | 1.62 µs | Python binding, argument parsing, PyTorch's dispatcher, recording the autograd node (C++) |
| `a @ b`, 4×4 | NumPy | 0.67 µs | |
| `a @ b`, 4×4 | NeuroGrad `Tensor` | 3.32 µs | |
| `a @ b`, 4×4 | PyTorch | 1.92 µs | |

A 4×4 matmul is 64 multiply-adds, a few nanoseconds of arithmetic. Every number in this table is therefore almost entirely overhead.

- **NeuroGrad tensor vs. PyTorch.** The tensor engine pays about 2.5 µs per operation on top of NumPy, roughly 1 µs more than PyTorch. All of NeuroGrad's bookkeeping is Python; PyTorch does most of its own in C++.
- **Scalar vs. tensor.** A scalar `Value` add (0.90 µs) is cheaper than a `Tensor` add, because it skips NumPy entirely. That matters at the smallest sizes, as section 4 shows.

## 2. A small network is almost all overhead

The smallest network (`h = 4`, 47 parameters, batch 1), split into phases on one thread:

| Engine | `zero_grad` + forward | backward | optimizer | whole step |
|---|---:|---:|---:|---:|
| NeuroGrad tensor | 63 µs | 56 µs | 5 µs | **125 µs** |
| PyTorch | 42 µs | 77 µs | 31 µs | **153 µs** |

The arithmetic here is a few hundred floating-point operations, well under a microsecond. Everything else is bookkeeping.

- **Forward, 63 µs.** The tensor engine's step builds a graph of 24 nodes: the input, the six weight and bias tensors, one constant inside the loss, and 16 operations. At roughly 3 µs per operation (section 1), those 16 operations account for about 50 µs. Most of the rest is `zero_grad` and the code that calls each layer.
- **Backward, 56 µs.** NeuroGrad sorts the 24 nodes and calls one Python closure per node.
- **Optimizer, 5 µs.** Six small NumPy updates.
- **PyTorch.** Its forward is faster (42 µs). Its backward (77 µs) and optimizer (31 µs) cost more. Both are built for generality: hooks, parameter groups and multiple devices. At this size that machinery *is* the cost. NeuroGrad's SGD is a 10-line loop with nothing to check.

That's why the tensor engine **matches or beats PyTorch on small networks**: 139 µs against 158 µs at 47 parameters and batch 1. Neither engine is doing much math. The comparison is simply between two different kinds of bookkeeping.

The same thing shows up in how little batch size matters. For the tensor engine at `h = 4`, going from batch 1 to batch 256 (256× the data) moves the step from 139 µs to 210 µs, only 1.5× longer. Most of the step doesn't depend on how much data there is.

## 3. Where PyTorch takes over

On one thread, PyTorch becomes at least 10% faster above roughly:

| Batch | PyTorch ≥ 10% faster above |
|---:|---:|
| 1 | ≈ 22,000 parameters |
| 32 | ≈ 6,400 parameters |
| 256 | ≈ 86 parameters |

These are the dotted lines in the chart, interpolated between the measured sizes. A bigger batch means more work per operation, so the fixed overhead stops mattering at a smaller model.

**What changes is memory, not the math.** For the one big matmul, on one thread:

| | NumPy (OpenBLAS) | NeuroGrad tensor | PyTorch (MKL) |
|---|---:|---:|---:|
| `(256×1024) @ (1024×1024)` | 8.01 ms | 9.91 ms | 7.94 ms |

The two math libraries are equally fast, at about 68 billion floating-point operations per second (0.54 GFLOP in 7.9 ms). The tensor engine's extra 1.9 ms isn't arithmetic either. As section 1 showed, it copies the 2 MB result and allocates a zero-filled 2 MB gradient for it. Fresh memory has to be mapped in by the operating system page by page, and that's slow.

The largest network at batch 1 makes the point. It has a million parameters but only one input row, so the arrays are big and the arithmetic is small:

| Engine (`h = 1024`, batch 1) | `zero_grad` + forward | backward | optimizer | whole step |
|---|---:|---:|---:|---:|
| NeuroGrad tensor | 1.45 ms | 1.81 ms | 1.10 ms | **4.43 ms** |
| PyTorch | 0.27 ms | 0.50 ms | 0.47 ms | **1.24 ms** |

The 1024×1024 weight matrix alone is 8 MB. Each phase handles it differently in the two engines:

- **`zero_grad`.**
  - NeuroGrad: allocates a fresh zero array for every parameter (`p.data * 0.0 + 0.0`, in [`optim.py`](../../src/neurograd/optim.py)).
  - PyTorch: sets the gradients to `None`. No memory is touched until backward writes them.
- **Forward.**
  - NeuroGrad: every operation's result is copied, and a zero gradient is allocated for it up front.
  - PyTorch: neither. It allocates gradients for intermediate results only during backward.
- **Optimizer.**
  - NeuroGrad: `p.data - lr * g` builds two new 8 MB arrays, one for `lr * g` and one for the result.
  - PyTorch: updates the weights in place with `param.add_(grad, alpha=-lr)`, a single pass over the memory.

Together that makes PyTorch **3.3× faster** at this size. At batch 256 there's much more arithmetic per byte of memory, and the gap closes to 1.27× (35.9 ms vs. 28.2 ms).

These are fixable. Possible improvements to the tensor engine:

- wrap operation results without copying them (`np.asarray` instead of `np.array` for data that was just computed);
- allocate gradients lazily, only during backward;
- update weights in place.

## 4. Threads help big arrays and hurt small ones

With default threads:

| | One thread | Default threads |
|---|---:|---:|
| PyTorch, `h = 1024`, batch 256 | 28.2 ms | 8.9 ms (3.2× faster) |
| NeuroGrad tensor, `h = 1024`, batch 256 | 35.9 ms | 23.5 ms (1.5× faster) |
| Big matmul, NumPy | 8.01 ms | 2.30 ms |
| Big matmul, PyTorch | 7.94 ms | 1.82 ms |
| PyTorch, `h = 16`, batch 256 | 244 µs | **1.23 ms (5× slower)** |

- **Big arrays.** Large matmuls split well across cores. PyTorch also parallelizes its element-wise operations, such as tanh, the gradient math and the update, so it gains much more from threads than the tensor engine does. NeuroGrad's copies and allocations stay single-threaded. Section 3's 1.9 ms on one big matmul becomes most of the cost once the matmul itself is spread over 24 threads: 6.98 ms for the tensor engine against 2.30 ms for plain NumPy.
- **Small arrays.** For small operations, waking and synchronizing 12 threads costs more than the work itself. That is the cause of the bump in the dashed orange line in the batch 256 panel.
- **Mixing libraries.** The thread-pool contention described under the fairness rules is the same effect at its worst. Two libraries' pools on the same cores can make things 100× slower. Real code mixing NumPy and PyTorch can hit this.

## 5. The scalar engine, and a garbage-collector surprise

The scalar engine builds about **3 graph nodes per parameter, per sample**: 154 nodes for the 47-parameter network and 13,654 for the 4,547-parameter one. Each node is a Python object.

- **Smallest network.** At 47 parameters and batch 1, that's 200 µs against the tensor engine's 139 µs. A 154-node graph of cheap scalar nodes is not much slower than a 24-node graph of expensive array nodes.
- **Larger networks.** The gap grows quickly:
  - 67,331 parameters at batch 1: 841 ms against 366 µs, about **2,300× slower**;
  - 4,547 parameters at batch 32: 2.94 s against 236 µs, about **12,000× slower**.

  Runs above 150,000 parameters × batch were skipped; they would take minutes each.

The cost per sample was the surprise. It should be roughly constant, but it grew with the batch. At `h = 16`, a step took 1.42 ms at batch 1 but 5.7 ms *per sample* at batch 32 (181.74 ms in all). Timing the same steps with Python's cyclic garbage collector switched off:

| `h` | batch | GC on | per sample | GC off | per sample |
|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 1.35 ms | 1.35 ms | 0.82 ms | 0.82 ms |
| 16 | 32 | 159 ms | 4.98 ms | 24.7 ms | 0.77 ms |
| 4 | 256 | 164 ms | 0.64 ms | 27.1 ms | 0.11 ms |

These GC-on figures were re-measured alongside the GC-off ones, which is why they differ a little from the main table.

**With the collector off, the cost per sample is flat. With it on, the collector takes over 80% of the time on the bigger graphs.** The cause is one line of design shared with micrograd: each node's `_backward` closure refers to the node itself. That's a reference cycle, so a finished graph can't be freed by reference counting alone. While the next graph is being built, the cyclic collector keeps running, and each full collection walks every live object, including the hundreds of thousands of nodes of the graph under construction.

The usual fixes:

- make `_backward` take the output node as an argument instead of capturing it, so there's no cycle;
- or pause the collector for the duration of a step.

This doesn't matter in the browser playground, whose expressions are tiny. It does show that an "obviously O(n)" Python loop can turn out not to be.

## 6. Why this matters for LLMs

Generating text with a language model is the batch 1 panel at a much larger scale. Each new token runs the whole model once, for a single position. A large model on a GPU performs thousands of operations per token, and each operation can be small. The fixed cost of launching each one (Python dispatch, then a GPU kernel launch of a few microseconds) can add up to more than the arithmetic. That is the left-hand side of the chart above.

The main tools for speeding up inference all attack the same fixed cost:

- **Batching requests together**, as inference servers do. Like moving from the batch 1 panel to the batch 256 panel, it gives each operation more work, and the crossover dropped from 22,000 to 86 parameters.
- **CUDA graphs** record a whole sequence of kernel launches once and replay it as a single launch, removing the per-operation launch cost.
- **`torch.compile`** fuses many small operations into fewer kernels and removes the Python dispatch between them. It's the general version of what a hand-written fused update like `param.add_(grad, alpha=-lr)` does for the optimizer.

The second lesson, from section 3, carries over too. Once the arithmetic is cheap, speed comes from how memory is used: avoiding copies, avoiding fresh allocations, updating in place. On GPUs that becomes the memory-bandwidth limit of large-model inference.

## Caveats

- **One machine.** One laptop CPU (8 performance cores and 8 efficiency cores) under WSL2. Results on another CPU will differ, especially for the default-thread run.
- **CPU only, `float64`.** On a GPU, or in `float32`, the crossover points would move.
- **PyTorch eager mode.** No `torch.compile` and no tuning. The default eager loop is what the plan set out to compare against.
- **Very small models only.** The model is a toy MLP. A transformer layer has more kinds of operation, but its overhead behaves the same way.

## Reproduce

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
python bench/run.py           # about 5 minutes; rewrites bench/results/ and the charts here
python bench/plot.py          # redraw the charts and print the tables, without re-measuring
python bench/run.py --quick   # small sizes and 5 repeats, a 10-second smoke test
```

`results.csv` has one row per measurement:

| Column | Meaning |
|---|---|
| `benchmark` | `op_add`, `op_matmul`, `op_matmul_big`, `train_step`, `phase_forward` / `phase_backward` / `phase_optimizer` / `phase_total`, `train_step_gc_on` / `train_step_gc_off` |
| `engine` | `python`, `numpy`, `scalar`, `tensor`, `torch` |
| `threads` | `1` or `default` |
| `hidden`, `batch`, `params` | Model size (training benchmarks only) |
| `repeats`, `inner` | Timed runs, and calls per timed run |
| `median_us`, `p10_us`, `p90_us` | Time per call in microseconds: median, 10th and 90th percentile |

`tests/test_bench.py` checks that the engines compute identical losses, that the phase timestamps don't change what a step computes, that engines really take turns, and that a `--quick` run produces the CSV, the environment file and both charts.
