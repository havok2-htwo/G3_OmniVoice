# OmniVoice performance experiments (2026-12-15)

Third round, this time on the **RTX 4090 box** (24 GB, Ryzen 9 5900X, Windows 11 WDDM, torch 2.10.0+cu130,
cuDNN 9.12, omnivoice 0.2.1, transformers 5.10.2). The GPU was otherwise idle. Settings as served: `num_step` 25,
bf16, `torch.compile` dynamic, `packed_cfg`, `sdpa_prefer_cudnn`, `max_batch_size` 4, default voice SonjaV3.
Constraints for this round: no change of batch size, no material change of VRAM, nothing that is a quality knob.

Earlier rounds: `docs/perf-experiments-2026-10-16.md` (RTX 5090). Two of its conclusions do not hold on this box and
are corrected below (CUDA graphs, "the step is compute-bound").

## What limits a generate here

A forward of the LLM (28 layers) launches about 440 GPU kernels: 196 GEMMs, 28 cuDNN attention calls, the rest
Triton kernels. `torch.profiler` and synchronised timers on the compiled forward, 476 positions per row:

| | CPU time until the launches return | wall per forward |
|---|---|---|
| 1 row | 21 ms | 21 ms |
| 4 rows | 14 ms | 18.4 ms |

- At 1 row the forward takes exactly as long as the CPU needs to launch it: the GPU waits for the launcher.
  Eager (uncompiled) launches take 47 ms per forward regardless of batch size and length.
- Four times the tokens cost 25 % more time. Small batches are **launch-bound**, not compute-bound.
- A lone batch of 3 costs the same as a batch of 4 (see "GEMM kernel selection").

## Adopted: bit-identical, on by default

### 1. CUDA graph replay for small batches (`cuda_graph_max_rows`, default 2)

`packed_decode.py` captures the forward once per generate into a `torch.cuda.CUDAGraph` and replays it for the
remaining steps: one launch per step instead of ~440. The input tensors of the packed loop already live for the
whole generate and are updated in place, which is what a replay needs. Same kernels on the same inputs: the PCM
hashes match the direct loop for every batch size tested.

Never-repeated German sentences (8-32 words), medians, `_generate_batch_sync` in-process:

| rows | direct | CUDA graph | factor | graph pool |
|---|---|---|---|---|
| 1 | 529 ms | 171 ms | 2.7x | +86 MB |
| 2 | 599 ms | 385 ms | 1.55x | +226 MB |
| 3 | ~675 ms | ~655 ms | 3 % | +314 MB |
| 4 | ~1017 ms | ~997 ms | 2 % | +470 MB |

- Fixed ~7 s sentence, 1 row: 417-481 ms -> 160-164 ms.
- A stream's first sentence that preempts a running batch of 4 (`stream_first_preempt`): 506 ms -> 257 ms from
  request to result, both the batch and the urgent sentence bit-identical to their solo runs.
- Rows 3 and 4 gain 2-3 % and would add 300-470 MB, so the default limit is 2.
- Alternating batch sizes, 4 rounds of the fixed sentences, total time and peak reserved VRAM:

  | pattern | direct | graph up to 2 rows | peak reserved |
  |---|---|---|---|
  | 1, 4 | 4678 / 5564 ms | 3256 / 3228 ms | 3230 -> 3244 MB |
  | 2, 4 | 5390 / 5851 ms | 3292 / 3792 ms | 3154 -> 3322 MB |
  | 1, 1, 4 | 6939 / 6612 ms | 3688 / 4335 ms | 3230 -> 3244 MB |
  | 4, 4, 2 | 7104 / 7343 ms | 7902 / 6573 ms | 3158 -> 3322 MB |

  The batches of 4 inside these patterns are equally fast in both modes within this box's run-to-run spread.
- A capture costs about 15 ms; the first generate with a given row count runs step 0 directly so that
  `torch.compile` never compiles inside a capture.

Graph memory: captured activations live in a private allocator pool that `torch.cuda.empty_cache()` cannot see
while a graph of that pool lives. All graphs share one pool, kept alive by a trivial keep-alive graph (a pool dies
with its last graph: PyTorch asserts if a dead pool is passed again). The pool is about 90 MB for 1 row and 230 MB
for 2 rows; it is released before every cache trim (idle trim, unload, free-memory). VRAM effect: a run of single
sentences peaks lower than before (2638 -> 2328 MB), traffic that mixes batches of 2 with batches of 4 peaks up to
~170-230 MB higher than before (3154 -> 3322 MB measured), because the pool then exists next to the large batch's
working set. `cuda_graph_max_rows = 1` limits that to ~90 MB (+14 MB measured).

Failure handling: an exception inside a capture ends the capture, disables graphs for the process with a warning
and continues with direct launches (tested with an injected failure; the default CUDA generator stays usable).

Why the October test on the RTX 5090 saw only 2-3 %: `torch.compile(mode="reduce-overhead")` with fixed shapes,
before packed CFG and cuDNN attention existed, on a machine where the same forward was compute-bound. Whether the
5090 box is launch-bound today has to be measured there; the setting is the same on both.

### 2. All GPU work on one thread

cuDNN keeps its attention plans in a thread-local cache keyed on the exact shape (PyTorch
`aten/src/ATen/native/cudnn/MHA.cpp`). Measured here:

- building a plan for a new (rows, length): **37 ms** (SDPA alone), independent of the batch size;
- the same shape on another thread: built again (270 ms first seen, 220 ms repeat, 264 ms on a fresh thread);
- host RAM: **+1.15 MB private bytes per new shape, never freed** (60 new shapes: +69 MB).

The synthesizer used `asyncio.to_thread`, i.e. whichever thread of the shared default pool was free. It now owns a
single `omnivoice-gpu` thread for load, warm-up, render, trim and unload. Bit-identical.

### 3. Idle cache trim after a delay (`cuda_memory_trim_idle_delay_s`) - built, off by default

The trim runs the moment the queue is empty, so every isolated request re-acquires its working set from the
driver. Same batch warm vs right after the trim:

| rows | warm | after the trim |
|---|---|---|
| 1 (graph) | 163 ms | 170 ms |
| 2 (graph) | 282 ms | 281 ms |
| 3 | 628 ms | 688 ms (+60) |
| 4 | 632 ms | 752 ms (+120) |

With a delay, requests that follow each other within that time keep the cached blocks. The server check below
showed the price: without a trim between requests the allocator keeps the blocks of every batch shape it has seen,
and the process peaked about 550 MB higher (4242 -> 4788 MB on the GPU) with no measurable gain in that check. The
default therefore stays `0` (trim at once, as before); the setting exists for boxes with VRAM to spare.

### Server check over HTTP

Real server on the RTX 4090, never-repeated sentences, voice SonjaV3: 8 lone requests, 6 streamed requests, 3 waves
of 4 concurrent requests, one text of 12 sentences. VRAM is the whole GPU as `nvidia-smi` reports it (about
1.1 GB of it belongs to the desktop), sampled every 0.2 s.

| graph rows | trim delay | lone median | first streamed bytes | 4 concurrent | 12 sentences | peak VRAM |
|---|---|---|---|---|---|---|
| 0 | 0 (before) | 751 / 519 ms | 643 / 581 ms | 759-964 ms | 2404 / 2318 ms | 4242 MB |
| 2 | 0 (default now) | 286 ms | 303 ms | 791-869 ms | 2433 ms | 4298 MB |
| 0 | 5 s | 671 ms | 606 ms | 746-858 ms | 2588 ms | 4788 MB |
| 2 | 5 s | 295 / 272 / 224 ms | 281 / 301 / 247 ms | 799-969 ms | 2423 / 2347 / 2521 ms | 4926 MB |

Idle VRAM after the trim is 3536 MB without and 3572 MB with graphs.

### 4. Warm-up with one and with two rows

`torch.compile(dynamic=True)` specialises a batch dimension of 1, so the first batch of two or more sentences after
a start compiled a second graph under load: **35-41 s with a warm Inductor cache, 85 s cold**, with the single
worker blocked. Since packed CFG the warm-up only ever saw 1 row (stock CFG had 2). The warm-up now generates 1 row
and then 2 rows; the start takes that much longer instead. The multi-row graph is now always compiled from the
warm-up pair, so batched audio no longer depends on which real batch came first after a restart.

### 5. 1 ms timer tick for the server process

asyncio timeouts end on a Windows timer tick (15.6 ms by default). The 30 ms batch window therefore lasted 37.0 ms
on average (max 46.5 ms) for every lone request; with `timeBeginPeriod(1)` it is 31.4 ms (max 31.9 ms).

## Built, off by default: `packed_length_bucket`

Rounds the padded row length up to a multiple (32 suggested) so that cuDNN plans repeat: about 60 lengths per row
count instead of ~2000. With the plans built, never-repeated sentences:

| rows | exact length | bucket 32 |
|---|---|---|
| 1 | 1868 / 1890 ms for 8 sentences | 1595 / 1657 ms (-12 to -15 %) |
| 2 | 3333 / 3454 ms | 3145 / 3275 ms (-5 %) |

It also bounds the host RAM that plans take (about 250 plans, ~290 MB, instead of 1.15 MB for every new shape).

Not bit-identical: the padded shape changes kernel rounding, and with the stochastic sampler one flipped token
gives another take for the same seed, not a slightly different one (correlation of the two waveforms ~0.1).
Identical items: 21 of 30 at 1 row, about half in batches of 2 and 4. The takes are equally valid, and an item's
audio in a batch already depends on its neighbours through the same padding, but it is a change of what a seed
returns, so it stays off until a listening test.

## Measured, not built

### GEMM kernel selection (the reason a batch of 3 costs as much as a batch of 4)

cuBLAS picks different bf16 kernels depending on the row count M = rows x length. Microseconds per GEMM on the
4090, replayed from a CUDA graph:

| M | 1024->1024 | 1024->3072 | 3072->1024 |
|---|---|---|---|
| 320 | 30.6 | 55.4 | 61.6 |
| 476 | 10.6 | 25.7 | 25.4 |
| 512 | 10.9 | 28.1 | 26.2 |
| 600 | 28.9 | 30.0 | 36.8 |
| 800 | 15.9 | 38.2 | 43.0 |
| 1024 | 16.3 | 42.8 | 40.9 |
| 1200 | 35.1 | 53.7 | 62.1 |
| 1428 | 24.2 | 63.6 | 65.5 |
| 1904 | 28.6 | 82.0 | 77.8 |
| 2856 | 42.6 | 120.4 | 118.6 |

A 1024x1024 GEMM at 600 rows takes 2.7x as long as at 512 rows, and at 1200 rows 2.2x as long as at 1024.
Below ~450 rows every shape is slow. Two ways to use this, both change rounding and therefore need the same
listening test as the length bucket:

- fuse q/k/v (and gate/up) into one GEMM each, which moves the work onto the wider kernels;
- choose the padded length so that M avoids the slow ranges.

Fusion measured with the real weights of layer 0 (q 1024->2048, k and v 1024->1024, o 2048->1024, gate and up
1024->3072, down 3072->1024, no bias), all seven GEMMs of a layer in microseconds:

| M | today | q/k/v and gate/up fused | |
|---|---|---|---|
| 476 | 123 | 111 | -10 % |
| 600 | 181 | 153 | -15 % |
| 952 | 214 | 205 | -4 % |
| 1200 | 298 | 273 | -8 % |
| 1904 | 411 | 397 | -3 % |
| 2856 | 627 | 591 | -6 % |

The fused output is not bit-identical to the separate GEMMs (checked). GEMMs are roughly 60 % of a forward at 4
rows, so this is 2-4 % for a full batch and up to ~9 % for a single row, at the price of replacing the projection
weights by fused copies (VRAM flat only if the originals are dropped). Not built.

### Other findings

- Upstream k2-fsa/OmniVoice HEAD (`e3c7218`) differs from the pin `08be0b4` only by a tokenizer repository
  rename; nothing to gain from an update.
- First-seen shape, 4 rows, allocator already large enough: +50 ms (the cuDNN plan). The +220 ms seen with
  growing sizes was allocator growth, which the delayed trim covers.
- Batch-of-4 medians on this box vary between runs (522 to 750 ms for the same fixed batch); compare minima or
  interleave when measuring.

## Scripts

In the scratch folder of the session: `bench/daemon.py` (loads the model once like the server and executes command
files, so one experiment takes seconds), `bench/cmds/*.py` (one file per experiment above), `bench/http_bench.py`.
