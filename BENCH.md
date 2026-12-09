# Zeru measurements

Every number here was measured on the stated hardware. Where a figure was
later found wrong it is corrected in place and the error recorded, because
the mistakes have been as instructive as the results.

## Corrections, newest first

| Claim | Reality | Cause |
|---|---|---|
| Qwen3 expert cost 962 MB/token | **1019 MB** | omitted biases; MLX is asymmetric |
| MoE kernels at 114 GB/s, 88% of roofline | **35.5 GB/s on real weights** | benchmark buffers filled with one repeated value, which the GPU caches |
| Remaining CUDA gap is CPU encoding | **encoding is 1%** | attributed by subtraction instead of measurement |
| CUDA graphs will give ~40% | **7.3%** | extrapolated from one isolated launch; back-to-back launches pipeline |
| Attention limited by threadgroup count | **limited by threadgroup memory** | 16 KB of reduction slots allowed only 2 blocks per core |
| Speculative expert prefetch will help | **slower** | the experts it predicted were already resident |

Rules adopted as a result, and now followed throughout:

1. Never benchmark with buffers full of a repeated value. Use real weights.
2. Never attribute cost by subtracting one measurement from another.
3. Any figure above the measured roofline is cache, not speed.
4. End-to-end throughput is the result; component timings only decide what
   to work on next.

---

# Measurements — M5, 16 GB, 2026-12-06

All numbers measured on this machine. Where something is modeled rather than
measured, it says so.

## 1. Artifact open (cold start)

12.89 GB artifact, cold cache, separate process:

| Phase | Time |
|---|---|
| `open()` — open + 256 B pread + validate + mmap | **8 us** |
| `drop()` — munmap | 3 us |

Constant in file size: nothing is read or parsed. vLLM spends ~2 s on
`import torch` before touching a model.

**Caveat:** this measures the loader only. No kernels, no GPU, no tokens.

## 2. Storage bandwidth — the number that governs streaming

Scattered 2.36 MB reads (one expert at Q4), cold cache before every run:

| Path | 1 thread | 4 | 8 | 16 |
|---|---|---|---|---|
| mmap page faults | 0.46 | 1.01 | 1.80 | 2.35 GB/s |
| **pread** | **4.91** | **7.51** | **7.63** | 7.03 GB/s |

Sequential whole-file read: **6.7 GB/s** (device ceiling).

**Threaded pread hits device bandwidth. Page faults get 31% of it.**
Single-threaded pread beats 16-threaded mmap.

### Design consequence

The loader should mmap for *layout* — zero-copy addressing, instant open —
but expert streaming must use explicit threaded `pread` into the cache, not
demand paging. `Residency::Mapped` stays correct for dense weights;
MoE experts need a different path.

This inverts the original plan, which assumed madvise(WILLNEED) prefetch on
the mapping would be enough. It is not.

## 3. Expert cache simulation

Qwen3-30B-A3B shape, 48 layers, 8/128 experts, 2.36 MB per expert at Q4.
Hit rates from simulation; tok/s = 7.63 GB/s ÷ bytes faulted per token.

Moderate skew + locality (the plausible case):

| Slots/layer | Cache RAM | Best policy | Hit rate | tok/s |
|---|---|---|---|---|
| 8 | 0.91 GB | LRU | 35.6% | 13.1 |
| 16 | 1.81 GB | pinned(8)+LRU | 54.6% | 18.5 |
| 32 | 3.63 GB | pinned(16)+LRU | 66.5% | 25.1 |
| 48 | 5.44 GB | pinned(24)+LRU | 74.8% | 33.4 |
| 64 | 7.25 GB | pinned(32)+LRU | 81.3% | 45.1 |

Even the pessimistic case (weak skew, weak locality) gives 65% at 64 slots.

**Policy ranking is stable across all three assumption sets:**
pinned+LRU > LFU > LRU > none, with Belady 8-15 points above the best real
policy. Profile-then-pin is worth roughly 6-8 points over plain LRU at
mid capacities — matching what the llama.cpp PoC reported (42% pinned,
56% pinned+LRU).

**Sweet spot: 32 slots/layer. 3.6 GB of cache, ~25 tok/s, 12 GB model on
16 GB of RAM.** That is usable, and it beats the 13 tok/s llama.cpp PoC
figure — though against a modeled trace, not a real one.

### What is modeled, not measured

Routing skew and temporal locality are synthetic. The generator reproduces
properties from the literature (Zipf-ish expert popularity, cross-token
reuse, per-layer independence) but is not a real model's routing. Absolute
hit rates must be rechecked against a real trace before being quoted.
Policy *ranking* is robust across the assumption sweep; absolute numbers
are not.

## Benchmark traps hit this session

**1. Sparse files.** The synthetic artifact was written by seeking past
holes, so most of it never hit disk. Reading holes returns zeros from the
kernel at ~50,000 GB/s. Always verify with `st_blocks * 512 ≈ st_size`.

**2. Elided reads.** The C benchmark accumulated into a local the compiler
could prove unused, so it deleted the loads. Fix: `volatile` sink. Symptom
was 49,684 GB/s — faster than RAM, which is the tell.

**3. Teardown counted as startup.** First open() measurement read 1447 us
because it included munmap of a mapping left hot by having just written the
file. Measure open and drop separately.

**4. Insufficient eviction.** Writing and reading 18 GB on a 16 GB machine
does not reliably evict a mapped file. A dedicated 14 GB eviction file read
before every single run does.

General rule: any result faster than ~7 GB/s on this machine is a cache hit
or a measurement bug, not a disk read.

---

# Expert cache — real implementation vs simulator (2026-12-06)

Replayed the captured OLMoE trace (1008 tokens, 16 layers, 8/64 experts)
through the actual `zeru-cache` code: real LRU, real threaded pread, real
bytes on disk.

| Slots/layer | Arena | Simulator | **Measured** | GB/token |
|---|---|---|---|---|
| 8 | 0.40 GB | 28.4% | **28.4%** | 0.288 |
| 16 | 0.81 GB | 54.1% | **54.1%** | 0.185 |
| 24 | 1.21 GB | 68.0% | **68.0%** | 0.129 |
| 32 | 1.61 GB | 78.5% | **78.5%** | 0.087 |
| 48 | 2.42 GB | 92.6% | **92.6%** | 0.030 |

Exact agreement at every capacity. The implementation does what the model
said it would, and 0 short reads / 0 errors across 59,250 reads.

## The throughput number in the replay is NOT disk bandwidth

The replay reports ~27 GB/s, which is four times the measured SSD ceiling
of 6.7 GB/s. Reason: the synthetic artifact is only 3.22 GB, so it fits in
RAM and most reads are served by the page cache.

Real disk-bound throughput is the earlier measurement: **7.63 GB/s with 8
pread threads**. To measure streaming honestly, the artifact must exceed
RAM, which needs the Qwen3-30B trace (128 experts, ~12 GB of experts).

What the replay DOES establish: the policy is correct, the I/O path is
correct, and the hit rates are real.

## Design note: wait() per layer is conservative

The replay calls `wait()` after every layer's request, serialising I/O with
compute. The real engine should issue layer N+1's reads before computing
layer N, using the router's lookahead. That overlap is not yet implemented
and is where the remaining latency win lives.

---

# Pipelining: closing the I/O/compute gap (2026-12-06)

Three modes over the real OLMoE trace, compute simulated by busy-wait
(absolute times meaningless; ratios are the result):

    serial    request -> wait -> compute
    overlap   request -> compute -> wait
    spec      overlap + speculative prefetch

| Config | overlap | spec |
|---|---|---|
| 8 slots, 100us/layer | **1.21x** | 1.14x |
| 8 slots, 400us/layer | **1.71x** | 1.51x |
| 16 slots, 100us/layer | **1.43x** | 1.42x |
| 16 slots, 400us/layer | **1.75x** | 1.75x |

## Overlap: 1.2-1.8x for free

Moving `wait()` after compute is the entire fix. No prediction, no extra
reads, no policy change. The router finishes before expert compute begins,
so the window already exists -- `replay.rs` was simply throwing it away.

The gain grows with compute time, as expected: more compute means more I/O
hidden behind it.

## Speculation: does not work here. Dropped.

Measured, as predictors of a layer's next expert set:

| Predictor | Accuracy |
|---|---|
| Same layer, previous token | 41.0% |
| Union of last 2 tokens | 51.2% |
| Union of last 4 tokens | 64.3% |
| **Layer N -> layer N+1** | **12.6%** |

12.6% is chance (8 of 64 = 12.5%). **Layers route independently**, so
nothing within a token can be predicted from the layer before it.

That leaves only cross-token prediction, which has nowhere to run:
layer l+1 of token t-1 was processed one iteration ago and is still
resident (measured 100% already-resident). The sole genuine target is the
next token's layer 0, prefetched while the last layer computes -- one
prefetch per token, so the ceiling is tiny by construction.

Measured at 10 slots: 1701 speculative reads, 29% already resident, and
the result was SLOWER (2.26s vs 2.08s) with hit rate slightly down and
6 GB of extra reads. Speculation evicts live working-set entries to make
room for guesses.

**Conclusion: implement overlap. Do not implement speculation.** The
`prefetch()` API stays (it is correct, and tested) but nothing calls it.

## Two benchmark bugs found while measuring this

1. First `spec` mode prefetched `at(t,l)` -- the experts `request()` had
   just made resident. 0 speculative reads, mode identical to overlap.
2. Second attempt prefetched `at(t-1,l+1)`, which the loop processed one
   iteration earlier. Also 100% resident.

Both looked like working code and reported plausible speedups. The tell was
`spec_reads == 0`; without that counter the benchmark would have "proved"
speculation worked when it never ran.

---

# Metal backend + paged attention (2026-12-06)

## Objective-C bridge

Hand-written bindings to objc_msgSend, no `metal`/`objc` crates. About
twenty selectors: device, queue, buffer, library, pipeline, command buffer,
encoder, dispatch.

Verified by running real kernels and checking computed values (8 tests):
vector add, scalar passing via setBytes, oversized-buffer rejection, and
200 repeated dispatches to catch retain/release errors.

Device facts (M5): SIMD width **32** (same as an NVIDIA warp -- tiling
should port to CUDA), max buffer 9.53 GB, unified memory, 1024 threads
per group.

## Paged attention kernel

KV stored as fixed-size pages plus a per-sequence block table, so sequences
share one pool without reserving max_seq_len each. Online (Flash-style)
softmax keeps a running max and sum, so no [seq_len] scratch is ever
allocated -- that array would otherwise bound context length.

Supports GQA: n_kv_heads < n_heads, several query heads per KV head. The
Qwen3-30B ratio is 32:4, an 8x KV saving before any quantisation.

Validated against an independent CPU reference (naive materialise-then-
softmax, sharing no structure with the kernel's online algebra), 9 tests:

| Test | What it would catch |
|---|---|
| single head | basic correctness |
| GQA 8 heads / 2 KV | head-group mapping |
| non-contiguous pages | **block-table indexing** -- an identity mapping would hide this |
| partial last page (len 1,7,15,17,31) | reading past seq_len into the next sequence |
| threadgroup sizes 32/64/128/256 | online-softmax merge algebra |
| 2048-token sequence | scratch-free reduction over 128 pages |

## Two kernel bugs found

**1. MSL attribute shapes.** Mixing `uint2 [[threadgroup_position_in_grid]]`
with `uint [[thread_position_in_threadgroup]]` is rejected: all position
attributes must agree in shape. Now all `uint3`.

**2. Uninitialised threadgroup memory -> NaN.** The reduction merged into
`sh_acc` before zeroing it, so garbage flowed through `exp()`. Single-head
tests PASSED because with one thread the merge loop never ran. Only the
multi-thread cases exposed it.

That is the argument for testing across threadgroup sizes: a reduction bug
is invisible at the smallest dispatch.

---

# Making attention fast (2026-12-06)

## Roofline first

A pure streaming kernel measures what the device can actually do:

| Buffer | GB/s |
|---|---|
| 16 MB | 70 |
| 64 MB | 107 |
| 256 MB | 130 |
| 1 GB | 130 |

**Peak: 130-138 GB/s.** Every memory-bound kernel is judged against this,
not against a spec sheet.

## Attention: 44.6 -> 81 GB/s (1.8x)

Qwen3-30B shape (32 heads / 4 KV heads / head_dim 128), 64 seqs x 2048 ctx:

| Threads/group | GB/s |
|---|---|
| 32 | 78.5 |
| **64** | **81.0** |
| 96 | 80.2 |
| 128 | 75.6 |
| 256 | 62.4 |

The 256 default was 1.3x slower than optimal. Cause: the reduction has only
32 slots, so threads beyond ~64 queue for the same slots while the barrier
serialises them. Raising the slot count would move this optimum -- worth
trying if attention ever becomes the bottleneck.

Reproducibility: 81.0 / 81.3 / 80.8 / 80.8 / 81.1 over five runs.

**81 of 130 GB/s = 62% of roofline.** Respectable, not finished.

## What did NOT work: vectorising loads

Changing the inner loops from `half` to `half4` (8 bytes per load instead
of 2) changed nothing: 44.6 GB/s before, 44.6 after. The bottleneck was
never load width -- it was reduction serialisation. The vectorised version
is kept because it is no worse and is the right shape for later work, but
it earned none of the speedup.

Worth recording as a reminder that the obvious optimisation was the wrong
one, and that measuring the roofline first is what made the real cause
findable.

## Measurement trap

Running the full sweep (which exercises six configurations in sequence)
reports 62.6 GB/s for the same config that measures 81 GB/s in isolation.
Earlier dispatches leave the GPU in a different state. Benchmark one
configuration per process invocation.

## Still open on attention

- 62% of roofline, not 90%.
- No comparison against MLX or llama.cpp attention yet.
- simdgroup_matrix not used; this is a scalar-accumulator kernel.
- Batch-1 decode (1 seq x 8192) hits 89 GB/s, better than batched, because
  one long sequence gives each threadgroup more work.

## Priority note

For a MoE decode step, expert matmuls (3 matrices x 8 experts per layer at
4-bit) dominate attention. Attention was optimised first because it was
already written; the quantised matmul kernel is where the larger win is.

---

# Q4 expert matmul (2026-12-06)

The kernel that actually dominates MoE decode: 8 active experts x 3
matrices x 48 layers = **1019 MB of weights read per token** for
Qwen3-30B-A3B. Attention reads a fraction of that.

(This section originally said 962 MB, which counted scales but not
biases. The MLX format is asymmetric and always carries both. Every
derived figure below is correspondingly ~6% optimistic; see the compiler
section at the end for the corrected arithmetic.)

## Ceiling

Streaming the same byte volume with no unpacking: **129 GB/s**, matching
the general roofline. So dequantisation must be free, or it costs tok/s
directly.

## Achieved

768 rows x 2048 cols, group size 64:

| Threads/group | GB/s | % of roofline |
|---|---|---|
| **32** | **89.1** | **69%** |
| 64 | 86.8 | 67% |
| 128 | 79.6 | 62% |
| 256 | 64.9 | 50% |

Small threadgroups win: one group per output row, and 2048 columns is only
256 uchar4 loads to share. Extra threads add reduction cost without adding
work. The 768 rows already supply enough threadgroups to fill the GPU.

Note this is the opposite of attention's optimum (64 threads there, 32
here) -- the right size depends on how much work one threadgroup owns, so
it must be measured per kernel rather than set globally.

## What this implies end to end

| Scenario | ms/token (experts only) | tok/s ceiling |
|---|---|---|
| At roofline (129 GB/s) | 7.4 | 135 |
| At current 89 GB/s | 10.8 | 93 |

Those numbers assume every expert is resident. With streaming from disk the
cache hit rate applies on top.

## Format

Nibble-packed, two weights per byte, index 0 in the low nibble. One f16
scale per 64 weights along the input dimension. Value = (nibble - 8) *
scale. Same convention as llama.cpp Q4_0 and MLX 4-bit, so existing
checkpoints import without conversion.

Known cost: scale = max|w|/7 makes the range asymmetric. The encoding has
a -8 level but no real weight maps to it, so one of 16 levels is wasted.
An asymmetric scheme with a zero-point would recover it. Test
`q4_symmetric_range_is_asymmetric_by_design` pins this so it is a decision,
not an accident.

## Verified against CPU

8 tests: nibble packing convention, quantise/dequantise roundtrip within
4-bit representable error, matvec vs CPU on the real 768x2048 expert shape,
stability across threadgroup sizes 32-256, and all-zero weights (scale 0
must not produce NaN).

Correctness is checked against the DEQUANTISED weights, not the originals.
Comparing to the originals would hide a kernel bug inside quantisation
noise.

---

# End-to-end decode: tokens/sec (2026-12-06)

First number comparable to another engine. Full path per layer:
RMSNorm -> Q projection -> paged attention -> output projection ->
RMSNorm -> router -> 8 experts x (gate, up, SwiGLU, down) -> accumulate.

## Result

Qwen3-30B-A3B shape, M5 16 GB, measured at 24 layers and extrapolated to 48
(linearity verified below):

| Context | 24 layers measured | **48 layers extrapolated** |
|---|---|---|
| 512 | 12.3 ms/token (81 tok/s) | **27 ms/token, ~37 tok/s** |
| 2048 | 15.9 ms/token (63 tok/s) | **32 ms/token, ~31 tok/s** |

Effective bandwidth 74-96 GB/s, i.e. **57-74% of the 129 GB/s roofline**.

## Why extrapolation is legitimate here

Bandwidth is flat with depth, so time scales linearly:

| Layers | ms/token | GB/s |
|---|---|---|
| 4 | 2.75 | 91.6 |
| 8 | 5.42 | 93.0 |
| 16 | 10.89 | 92.6 |
| 24 | 16.26 | 93.1 |

48 layers of this shape needs 15.9 GB of weights, which does not fit
alongside the OS on a 16 GB machine -- the exact problem the expert cache
exists to solve. Measuring 24 and doubling is honest; claiming a measured
48-layer number would not be.

## Context barely matters

24 layers: 11.3 ms at ctx 128 vs 15.9 ms at ctx 2048. A 16x context
increase costs 40% more time. Expert weights dominate, as predicted:
481 MB/token of experts against 201 MB of KV at ctx 512.

This is the structural reason MoE suits memory-constrained machines, and
why the expert cache is the right thing to have built first.

## Against the reference point

llama.cpp's Metal MoE prototype reached **13 tok/s** on an M1 Pro 16 GB for
Qwen3-30B-A3B (GitHub discussion #23324).

Zeru extrapolates to **~31-37 tok/s** on an M5 16 GB.

NOT a like-for-like comparison. Different silicon (M5 vs M1 Pro), and the
llama.cpp figure includes streaming experts from disk while this one
assumes weights are resident. The honest claim is that the kernels are in
the right performance class, not that Zeru is 2.5x faster.

## What is real and what is not

REAL: paged attention, Q4 matmuls, RMSNorm, router top-k, SwiGLU, residual
accumulation -- all running as Metal kernels on GPU, dispatched in one
command buffer per token.

NOT REAL:
- Weights are random, not a checkpoint. Outputs are meaningless numbers.
  This measures COST, not correctness as language modelling.
- No embedding lookup, no LM head over the vocabulary. A real model adds
  both, so actual tok/s will be LOWER.
- K/V projections are not written into the cache (decode measured against
  a pre-filled cache).
- Experts dispatch at fixed offsets rather than the router's choice. Same
  byte volume, same cost, but not the real indexing.
- Router weights are a constant 0.125 rather than read from sel_w.

The number is an upper bound on this hardware for this shape. Closing the
gaps above will move it down, not up.

---

# Zeru vs MLX on OLMoE-1B-7B-4bit (2026-12-06)

Same model, same weights, same quantisation, same GPU.

## Format verification first

**MLX does not use the Q4_0 convention.** Checked before trusting any
number:

| | Formula | Packing |
|---|---|---|
| Q4_0 / llama.cpp | `(nibble - 8) * scale` | 2 nibbles per byte |
| **MLX** | **`nibble * scale + bias`** | **8 nibbles per u32, LE** |

Verified against `mx.dequantize` on real OLMoE weights: nibbles
[12,7,5,12...] with scale -0.005234, bias 0.047119 give
[-0.01569, 0.01048, 0.02095...], matching exactly.

Loading a checkpoint with the wrong formula produces plausible numbers, not
an error. A second kernel (`q4_mlx_matvec`) implements the MLX scheme, and
`verify_mlx` checks it against MLX's own computed output on a real tensor:

    CPU dequantise vs MLX: max abs error 0.000331
    GPU kernel vs MLX:     max abs error 0.000330

That is f16 rounding, not a format difference. **Zeru's kernel agrees with
MLX on real checkpoint weights.**

## Throughput

| Engine | tok/s | Notes |
|---|---|---|
| MLX (mlx-lm) | **144.7** | median of 5 runs, 100 tokens each |
| Zeru | 138.6 | kernels only, no LM head |
| **Zeru + LM head (estimated)** | **~126** | the honest figure |

Zeru's decode path skips the embedding lookup and the LM head over 50,304
vocab entries. That head is 58 MB/token against Zeru's measured 579 MB, so
adding it costs ~10%: 7.22 -> 7.94 ms/token.

**Honest result: Zeru is ~13% slower than MLX.**

Zeru's effective bandwidth is 80.2 GB/s, 62% of the 129 GB/s roofline, so
MLX is reaching roughly 71%. The gap is optimisation headroom, not an
architectural deficit.

## What this does and does not establish

ESTABLISHED:
- The Q4 kernel is numerically correct against a real checkpoint.
- The kernels are competitive with a mature, Apple-optimised engine on
  first attempt, within 13%.

NOT ESTABLISHED:
- Zeru still cannot generate text. No embedding, no LM head, no tokeniser
  wiring, weights not loaded from the checkpoint into the decode path.
- The comparison is decode cost only. MLX's number includes prompt
  processing across 100-token generations.

## Ollama not benchmarked

Not installed, and would need ~100 MB plus a separate ~4 GB GGUF download.
MLX is the better comparison regardless: identical weights and quantisation
format, so the measurement isolates kernel quality. Ollama would add GGUF
conversion differences as a confounder. Worth doing later as a third point,
not as the primary reference.

---

# Zeru generates text (2026-12-06)

```
prompt: "The capital of France is"

ZERU: ' Paris.\n\nThe Louvre is a world-f'
MLX:  'Paris.\n\nThe Louvre is a world-'
```

**Identical output**, token for token, from the real OLMoE-1B-7B-4bit
checkpoint. Logits match too: top-5 [7785, 417, 671, 247, 1051] with values
[15.469, 11.565, 11.036, 10.993, 10.754] against MLX's
[15.469, 11.562, 11.031, 10.992, 10.766].

Zeru is an inference engine, not a benchmark.

## Two bugs, both found by comparing layer-by-layer against MLX

The first output was ' not at this time in the EU.' -- fluent English, but
wrong. Fluent-but-wrong is the characteristic failure of a numerical bug in
a transformer: RMSNorm rescales after every layer, so errors stay bounded
and the text stays grammatical while the facts go.

**Bug 1: f16 subnormal conversion.** `f16_to_f32` normalised the mantissa
and then wrote the exponent as `e + 127 + 15` instead of `e + 127 - 15`.
f16 bits 32 (1.907e-06) came back as 512.0, an overshoot of 2^30.

Only in the CPU debug path, so it corrupted diagnostics rather than output
-- but it made the embedding look 340,000x too large and sent the first
investigation in the wrong direction. Every synthetic test used
normal-range values; real checkpoint weights are full of subnormals.

Fixed by computing `mant * 2^-24` directly instead of normalising, which
removes the chance to get the exponent wrong at all.

**Bug 2: the router. This was the real one.**

Two errors in one kernel:

1. The weight must be `softmax(logits)[expert]`, not `exp(logit)`. Softmax
   normalises over all 64 experts, including the 56 not selected.
2. **OLMoE sets `norm_topk_prob = false`**, so the selected weights are
   used as-is and sum to ~0.999. The kernel divided by their sum
   unconditionally.

Together these doubled every layer's output: layer 0 std was 0.0139 against
MLX's 0.0069. Qwen3 sets `norm_topk_prob = true`, so this is a per-model
flag, not a constant.

## Method that found it

Dump the hidden state after the embedding and after each layer, from both
engines, and compare mean and std:

| | MLX | Zeru (before fix) |
|---|---|---|
| after embed | mean +0.00004, std 0.00311 | matched |
| after layer 0 | std 0.00688 | **0.01389 (2x)** |

The embedding matching ruled out loading and dequantisation. The exact
factor of 2 at layer 0 pointed at a normalisation, not an indexing error.
Breaking MLX's layer 0 into attention / residual / MoE / residual located
it in the MoE branch within minutes.

This is worth keeping as the standard procedure: **compare intermediate
states, not final output.** Final output tells you something is wrong;
intermediate states tell you where.

## Speed with real weights

31.5 tok/s generating 31 tokens, versus MLX's 144.7 tok/s on the same model.

Zeru is 4.6x slower here, NOT the 13% gap the kernel benchmark suggested.
The difference is dispatch overhead, not kernel speed: `generate` commits
and waits three times per layer (attention, experts, head) because the
router's choice must come back to the CPU to index expert buffers. That is
16 layers x 3 round trips = 48 GPU synchronisations per token, against
MLX's single graph.

The fix is indirect dispatch or an expert-indexed kernel that reads the
router's output on the GPU. The kernels themselves are already within 13%.

## Status

- 28 tests passing
- Loads real safetensors (9,527 tensors, zero dependencies)
- Matches MLX exactly on logits and generated tokens
- 31.5 tok/s, with a known and fixable 4.6x dispatch overhead

---

# Closing the dispatch gap (2026-12-06)

| Stage | tok/s |
|---|---|
| Original (per-expert dispatch, CPU readback) | 31.5 |
| Fused MoE kernel | 48.2 |
| **+ single command buffer per token** | **~63** |
| MLX | ~155 |

**2x faster, same tokens**: output stayed byte-identical to MLX at every
step (`7785,15,187,187,510,6100,39798,310,247,1533,14,71`).

## What the profiler actually said

Per-token breakdown before the fix:

    total 37.25 ms
      attn+router  7.58 ms (20%)
      expert path 28.49 ms (76%)   <- here
      cpu readback 0.01 ms (0%)    <- NOT the problem

The CPU readback of the router's choice cost nothing measurable. The cost
was **640 dispatches per token** in the expert path (5 per expert x 8
experts x 16 layers) at ~0.045 ms of fixed launch cost each: 28.5 ms of
overhead against 5.1 ms of actual data movement.

## Fix 1: fuse the expert path

One kernel per stage that loops over all selected experts internally,
reading the router's output from a GPU buffer. 40 dispatches per layer
becomes 3.

A first version looped over experts inside `moe_down_accum` with a
threadgroup barrier in the loop, which serialised all 8. Splitting it into
`moe_down` (one threadgroup per row x expert) plus a `moe_reduce` pass
parallelised it.

Isolated kernel performance (`bench_moe`):

| Threads | gate_up | down |
|---|---|---|
| 32 | 0.185 ms (102 GB/s) | 0.131 ms (72 GB/s) |
| 64 | 0.165 ms (**114 GB/s**) | 0.140 ms (68 GB/s) |
| 128 | 0.245 ms (77 GB/s) | 0.243 ms (39 GB/s) |

gate_up reaches **88% of the 129 GB/s roofline**. The kernels total
4.88 ms/token against a 5.1 ms theoretical floor -- they are essentially
done.

## Fix 2: one command buffer per token

Even fused, `generate` committed 16 times per token. Measured cost of a
`commit_and_wait`: **0.261 ms**, so 16 of them is 4.2 ms of pure stall.
Encoding the whole token -- embedding, all 16 layers, LM head -- into a
single command buffer removed it.

Also hoisted a per-token buffer allocation out of the loop.

## Remaining gap: ~63 vs ~155 tok/s

Kernels account for 4.9 ms/token. Measured is ~15.9 ms. The missing 11 ms
is CPU-side encoding: ~130 `setBuffer`/`setBytes`/`dispatch` calls per
token, each crossing the Objective-C message-send boundary.

MLX avoids this by building the command buffer once and replaying it.
The fix for Zeru is the same idea the compiler was designed for: the
execution tape should be encoded once into a reusable command buffer,
with only the changing scalars (position, sequence length) rebound.

That is a real argument for the artifact format rather than a workaround --
the tape exists precisely so dispatch can be precomputed.

## Measurement note

Throughput climbs across consecutive runs (54 -> 69 -> 72 tok/s) as the GPU
clocks up. Numbers here are after a 120-token warm-up, and still vary
59-67 tok/s run to run. Any single measurement of this engine is +/- 15%.

---

# Chasing the rest of the gap (2026-12-06)

| Stage | tok/s |
|---|---|
| Original | 31.5 |
| Fused MoE | 48.2 |
| Single command buffer | ~63 |
| **+ parallel router** | **~74** |
| MLX | ~155 |

**2.3x total, output unchanged** at every step.

## The plan was wrong, and measuring said so

Last session concluded the remaining gap was "CPU-side encoding, ~130
message sends per token" and proposed encoding the tape once into a
reusable command buffer.

First I checked whether Metal allows that:

    -[IOGPUMetalCommandBuffer validate]: failed assertion
    'commit an already committed command buffer'

**Command buffers cannot be replayed.** Indirect command buffers (ICBs) can
be -- verified working on this M5, encode once and execute every token.

Then I measured the thing ICBs would fix:

    CPU encoding:     0.12 ms (1%)
    GPU execute+wait: 11.76 ms (99%)

**CPU encoding was never the bottleneck.** Building the ICB machinery would
have been days of work for a 1% ceiling. The earlier estimate attributed the
gap to encoding by subtraction -- total minus isolated kernel time -- which
silently assumed everything unaccounted for was CPU cost.

## Where the GPU time actually goes

Each component measured in isolation:

| Component | Time | Bandwidth |
|---|---|---|
| Expert matmuls | 4.88 ms | 102-114 GB/s |
| Q/K/V/O projections (64) | 1.37 ms | 110 GB/s |
| LM head | 0.49 ms | 119 GB/s |
| RMSNorms (48) + routers (16) | 1.61 ms | n/a |
| **Sum** | **8.34 ms** | |
| **Measured GPU** | **11.68 ms** | |

The big matmuls are at 79-92% of the 129 GB/s roofline. They are done.

## The fix that worked: parallel router

The router's top-k ran on ONE thread scanning 64 experts k times while the
other 63 idled. It cost **0.066 ms per call** -- more than the entire
50,304-row LM head matmul (0.049 ms per row-block).

Rewritten as a cooperative threadgroup reduction: **0.029 ms**, a 2.3x
improvement on that kernel and ~11 tok/s end to end.

General lesson: a kernel that reads almost no data can still dominate if it
runs at 1/64th of the GPU's width. Bandwidth is the right metric for
matmuls and useless for control-flow kernels.

## Remaining 3.3 ms, unexplained

Attention plus the small utility kernels (RoPE, KV write, cast, accumulate)
are not individually measured yet. 292 dispatches per token at ~0.01 ms of
launch overhead would be ~3 ms, which fits -- but that is an inference, and
the last inference of this kind was wrong. It needs measuring before any
more work is aimed at it.

## Honest status vs MLX

~74 vs ~155 tok/s: Zeru is 2.1x slower. The matmul kernels are at
roofline; the gap is dispatch count and the kernels not yet profiled.
MLX fuses far more aggressively into fewer, larger kernels.

---

# CORRECTION: earlier bandwidth numbers were wrong (2026-12-06)

Two claims in the sections above are retracted.

## Retraction 1: "gate_up reaches 114 GB/s, 88% of roofline"

`bench_moe` allocated weight buffers filled with a single repeated value
(`0x5A5A5A5A`). The GPU caches that, so the kernel was never reading from
memory at all. With **real checkpoint weights** the same kernel at the same
threadgroup size measures **35.5 GB/s**, not 114.

The kernels were never at 88% of roofline. That number was a measurement
artifact of synthetic data.

## Retraction 2: "the remaining gap is CPU-side encoding"

Measured directly: CPU encoding is **0.12 ms of 11.9 ms, i.e. 1%**. The
earlier claim was derived by subtracting isolated kernel times from the
total and attributing the remainder to the CPU, without measuring it.

Metal command buffers also cannot be replayed at all (verified: commit
throws). Indirect command buffers can, and work on this M5 -- but they
would address the 1%, so building them would have been wasted work.

## What measuring every stage actually showed

Each kernel timed individually, with real weights, in its own command
buffer (`stages.rs`):

| Stage | ms/token | count | ms each |
|---|---|---|---|
| moe gate+up | 8.49 | 16 | 0.531 |
| moe down | 6.38 | 16 | 0.399 |
| attention | 4.40 | 16 | 0.275 |
| router topk | 2.16 | 16 | 0.135 |
| qkvo projections | 1.36 | 64 | 0.021 |
| lm_head | 0.54 | 1 | 0.540 |
| everything else | 0.63 | 180 | — |

Note the SUM is 23.96 ms while `generate` measures 11.9 ms for the same
work. `stages.rs` uses one command buffer per kernel, so every row carries
~0.26 ms of commit overhead. **Per-stage times here are upper bounds; the
ratios between them are what matters.**

## Threadgroup tuning, redone on real weights

| Threads | gate_up GB/s | down GB/s |
|---|---|---|
| **32** | **165** | **101** |
| 64 | 156 | 92 |
| 128 | 138 | 70 |
| 256 | 109 | 50 |
| 512 | 80 | 30 |

Reproducible to three digits across three runs. **32 threads is optimal,
which is what was already configured** -- so no change, but now verified
rather than assumed.

These figures exceed the 129 GB/s roofline because 150 repetitions hit the
same 8 experts, which stay cached. Real decode touches a different set each
token, so the true figure is between this and the 35.5 GB/s cold number.

## Method going forward

1. Never fill benchmark buffers with repeated values. Use real weights.
2. Never attribute time by subtraction. Measure the component directly.
3. Check any result against the roofline; above it means caching, not speed.
4. Report the end-to-end number as the result. Component times are for
   deciding what to work on, not for claiming performance.

## Verified end-to-end

~73 tok/s (74.3 / 73.1 / 71.4 over three warmed 200-token runs), output
byte-identical to MLX. MLX is ~155 tok/s on the same model and machine.

---

# Three optimisations attempted, two worked (2026-12-06)

Baseline before this round: ~74 tok/s. After: **~78 tok/s** (median of six
400-token runs: 77.4, 77.5, 77.6, 78.9, 79.3, 80.6). Output byte-identical
to MLX throughout.

All kernel numbers below are measured on REAL checkpoint weights.

## 1. uint4 loads — WORKED (+2 tok/s)

Changed both MoE kernels from `uint` to `uint4` loads: 16 bytes per
instruction instead of 4.

The effect was not a uniform speedup but a shift in the optimum:

| Threads | gate_up before | gate_up after |
|---|---|---|
| 32 | **165 GB/s** | 115 |
| 64 | 156 | **165** |

Same peak bandwidth, but reached with 64 threads instead of 32. The gain
came from `down`, which improved from 109 to 118 GB/s.

## 2. Manual unroll by 2 — FAILED, reverted

Issued two uint4 loads before consuming either, intending to keep a second
memory request in flight.

Measured **135 GB/s against 164** for the un-unrolled version. The compiler
already schedules these loads well, and the branching needed for the
odd-length tail cost more than the unroll saved. Reverted.

## 3. Fusing gate+up+down — STRUCTURALLY IMPOSSIBLE

`down` row r needs every one of the 1024 `acts` values for its slot, and
those come from 1024 separate `gate_up` threadgroups. Combining them would
need a device-wide barrier inside a dispatch, which Metal does not provide.

The alternative -- one threadgroup per slot covering the whole ffn
dimension -- means 8 threadgroups for 8.4 MB, far too little parallelism.

Not attempted further. Recording it so it is not retried.

## 3b. Two rows per down threadgroup — WORKED (+2 tok/s)

The analysis for (3) showed why `down` was slower than `gate_up`: a down
row is 576 bytes of weights against gate_up's 1152, so each threadgroup had
half the sequential run.

Pairing adjacent rows per threadgroup doubles the run:

| | before | after |
|---|---|---|
| down @ 32 threads | 118 GB/s | **130.5 GB/s** |

Dispatch grid halved to compensate.

## Current per-kernel configuration

| Kernel | Threads | GB/s |
|---|---|---|
| moe gate_up | 64 | 165 |
| moe down | 32 | 130 |

The two differ because their row lengths differ. A single global
threadgroup size would leave ~10% on the table.

## Status

~78 tok/s against MLX's ~155. Still 2x behind, but the MoE kernels are now
the fastest part rather than the bottleneck they were.

---

# Attention: the real limiter was threadgroup memory (2026-12-06)

**78 -> ~89 tok/s** (median of six 400-token runs). Output byte-identical
to MLX. 28 tests passing.

## Measuring first exposed a stale number

The old attention benchmark used the Qwen3-30B shape (GQA, 32/4 heads) with
uniform synthetic KV, and reported 81 GB/s. Re-measured at OLMoE's actual
shape (16/16 heads, full MHA) with distinct KV data:

| ctx | ms | GB/s |
|---|---|---|
| 64 | 0.260 | 2.0 |
| 256 | 0.277 | 7.6 |
| 1024 | 0.343 | 24.5 |

**7.6 GB/s at ctx 256 -- 6% of roofline.** And note the time barely moves
with context: 0.26 ms for 0.5 MB, 0.28 ms for 2.1 MB. Four times the data
for 6% more time is the signature of idle hardware, not slow memory.

## First hypothesis: too few threadgroups. WRONG.

Decode dispatches (1 seq x 16 heads) = 16 threadgroups on a GPU with ~10
cores. The obvious fix is to split the sequence into chunks so each head
gets several threadgroups, merging the partial online-softmax states
afterwards (which is exact, since the merge is associative).

Built it. **It was slower at every setting:**

| chunks | ms @ ctx 256 |
|---|---|
| 1 (original) | 0.277 |
| 2 | 0.293 |
| 4 | 0.580 |
| 16 | 1.088 |

More threadgroups made it monotonically worse, which says the limit was
never the number of threadgroups.

## Actual cause: 16 KB of threadgroup memory per group

The reduction used 32 slots:

    threadgroup float sh_acc[32][128];   // 32 x 128 x 4 = 16 KB

On a ~32 KB threadgroup memory budget that allows **two threadgroups per
core**. Dispatching more could not help -- they queued. The split-sequence
version made it worse because it added groups that could not be resident.

Reducing to 8 slots (4 KB) allows eight groups per core:

| Slots | Threadgroup mem | ms @ ctx 256 |
|---|---|---|
| 4 | 2 KB | 0.158 |
| **8** | **4 KB** | **0.142** |
| 16 | 8 KB | 0.173 |
| 32 | 16 KB | 0.277 |

**0.277 -> 0.142 ms, a 2x improvement from one constant.** 8 beats 4
because below 8 slots the reduction itself becomes the cost.

Bandwidth at ctx 256: 7.6 -> 14.8 GB/s. Still far from roofline, because
decode attention reads only 2 MB -- it is latency-bound by nature, not
bandwidth-bound. The gain came from hiding that latency behind more
concurrent threadgroups.

## Lesson

Occupancy on Apple GPUs is limited by three things: threads per group,
registers per thread, and **threadgroup memory per group**. The third is
invisible in a dispatch-count analysis, and it was the binding constraint
here. Any kernel declaring a large `threadgroup` array should have that
size swept before anything else is tuned.

The split-sequence kernel is kept in `attention.rs` as
`PAGED_ATTENTION_SPLIT_SRC` with its measurements recorded, so the approach
is not retried blindly. It may become useful for long-context prefill,
where there genuinely is not enough parallelism.

## Cumulative

| Stage | tok/s |
|---|---|
| First working version | 31.5 |
| Fused MoE | 48 |
| Single command buffer | 63 |
| Parallel router | 74 |
| uint4 + 2-row down | 78 |
| **Attention threadgroup memory** | **~89** |
| MLX | ~155 |

2.8x total. Now 1.7x behind MLX rather than 4.6x.

---

# Expert cache connected (2026-12-06)

Experts now stream from disk instead of being uploaded in full. Output is
byte-identical to the full-upload path:

    7785,15,187,187,510,6100,39798,310,247,1533,14,71

## Measured, 300 tokens

| Slots/layer | Resident | Hit rate | tok/s |
|---|---|---|---|
| 16 | **0.91 GB** | 50.2% | 36.9 |
| 32 | 1.81 GB | 73.1% | 29.0 |
| 48 | 2.72 GB | 92.7% | 38.9 |
| 64 (all) | 3.62 GB | 97.6% | 42.8 |

Hit rates match what the simulator predicted from the real routing trace
back at the start (16 slots -> 54%, 32 -> 78%, 48 -> 93%), which is the
first end-to-end confirmation that the early analysis was sound.

**0.91 GB resident against 3.62 GB of weights: a 4x reduction.**

The tok/s column is not monotonic (29.0 at 32 slots vs 36.9 at 16) because
disk reads interleave with GPU work and the page cache state differs
between runs. Treat these as the same order of magnitude, not a ranking.

## How it works

1. `pack_experts` rewrites the checkpoint's scattered expert tensors into
   fixed-size page-aligned blocks, one per (layer, expert). This is the job
   the Zeru compiler will eventually do.
2. `SlotMap` maps expert ids to a bounded set of slots per layer, LRU.
3. Misses are filled by threaded `pread` into a page-aligned arena.
4. The arena is wrapped as a Metal buffer with
   `newBufferWithBytesNoCopy` -- on Apple Silicon the CPU and GPU share it,
   so a cache fill needs no transfer. Verified by
   `no_copy_buffer_shares_memory_with_cpu`, which writes from the GPU and
   reads back through the original CPU pointer.
5. `moe_gate_up_slots` / `moe_down_slots` index the arena by slot instead
   of by expert id.

## The bug this found

First run produced token 0 at every position. The cache was healthy (97.4%
hit, 54 reads, 0 errors), so the fault was in how the kernels read the
arena.

`ExpertSizes::offsets()` advanced past each scale section by `sb * 2`
bytes. But `pack_experts` writes weights, then scales, then **biases** --
so each section is `sb * 4` bytes. Every offset after the first landed
inside the previous projection's biases.

`packed_bytes()` had the same error, so the block size was 3.34 MB instead
of 3.54 MB.

The existing test passed because it asserted the same wrong arithmetic:

    assert_eq!(o[2], sz.gate_w + sz.gate_sb*2);   // encoded the bug

Rewritten to check that the offsets exactly tile `packed_bytes()`, which
fails if either is wrong. That assertion then caught `packed_bytes()`
immediately.

Lesson: a test that restates the implementation's arithmetic verifies
nothing. The assertion has to come from an independent invariant -- here,
that the pieces tile the whole block with no gap or overlap.

## What this unlocks

OLMoE fits in RAM either way, so this is a demonstration rather than a
necessity. The point is Qwen3-30B: 15.9 GB of experts, which does not fit
on a 16 GB machine at all. At 16 slots/layer it would need ~2.3 GB
resident.

MLX cannot do this -- it loads the whole model or fails.

---

# CUDA backend: first contact (2026-12-06)

Hardware: Azure, 2x A100 80GB PCIe, driver 580.178.04, CUDA 12.0.
Both GPUs idle; two of the owner's processes were running (a `tp_nccl.py`
and a `llama-server`) and were left alone.

## Portability confirmed

The four non-Metal crates built and passed on Linux x86_64 with no changes:

    zeru-format    19 passed
    zeru-cache     15 passed
    zeru-cachesim   9 passed
    zeru-runtime     0 (no tests)

That is the architecture claim verified rather than asserted: the artifact
format, the mmap loader with its hand-written syscalls, and the expert
cache are genuinely vendor-neutral. Only kernels are per-backend.

## Device facts

| | M5 (Metal) | A100 80GB (CUDA) |
|---|---|---|
| Compute units | ~10 cores | 108 SMs |
| SIMD / warp width | 32 | 32 |
| Max threads per group | 1024 | 1024 |
| Shared / threadgroup memory | ~32 KB | 48 KB default, 164 KB opt-in |
| Memory | 16 GB unified | 85 GB device |
| **Measured read bandwidth** | **130 GB/s** | **1607 GB/s** |
| Theoretical peak | — | 1935 GB/s (83% achieved) |

**12.4x more bandwidth.** Warp width is identical, so tiling choices should
carry over; occupancy will not, since the A100 has ten times the SMs and
more shared memory per block.

## What this changes

The Mac work was shaped by scarcity: a 9.53 GB per-buffer cap, 16 GB total,
and an attention kernel limited by 16 KB of threadgroup memory. None of
those bind here. OLMoE's 3.6 GB of weights is 4% of one A100.

So the expert cache is not needed on this hardware for models of this size
-- it stays in the stack for the local half of the product, and for models
that exceed 80 GB.

Concretely, at 1607 GB/s the per-token expert budget changes:

| Model | Expert bytes/token | Floor at 1607 GB/s |
|---|---|---|
| OLMoE-1B-7B | 479 MB | 0.30 ms -> ~3350 tok/s |
| Qwen3-30B-A3B | 1019 MB | 0.63 ms -> ~1580 tok/s |

(Corrected: the first version of this table omitted biases.)

Those are bandwidth floors with compute free and no dispatch overhead, so
real figures will be well below. They set the target, not the expectation.

## Driver API, not runtime API

The backend binds `libcuda` directly (15 entry points, hand-written) rather
than linking the CUDA runtime. Same reasoning as the Metal backend: the
project owns its stack, and the driver API loads PTX at runtime, which
matches how MSL is compiled on the Metal side and keeps the artifact
format's "ship PTX, cache the binary" plan workable.

Kernels are written in CUDA C and compiled to PTX by `nvcc -arch=sm_80
-ptx`, then loaded through `cuModuleLoadData`.

---

# CUDA kernels: Q4 matmul and fused MoE (2026-12-06)

Ported from Metal and verified on an A100 80GB. Both match a CPU reference.

## Correctness

| Kernel | Max error vs CPU |
|---|---|
| `q4_mlx_matvec` | 0.00000 |
| fused MoE chain (gate+up, SwiGLU, down, reduce) | 0.036% of output scale |

The MoE figure is f16 rounding, not a format difference.

## Speed, and what limits it

| | GB/s | % of 1607 roofline |
|---|---|---|
| moe gate+up | 428 | 27% |
| moe down | 341 | 21% |
| **control kernel, same bytes, XOR only** | **1092** | **68%** |

The control reads exactly the bytes `moe_gate_up` reads, in the same
pattern, and does nothing with them. It reaches 1092 GB/s.

**So the access pattern is not the limit -- the dequantisation arithmetic
is.** That is the opposite of the Metal finding, where the same kernels
were memory-bound at 165 GB/s against a 130 GB/s-class roofline.

The reason is the 12.4x bandwidth gap. On the M5, unpacking nibbles was
free relative to waiting for memory. On an A100 the memory arrives 12x
faster while the unpack cost is unchanged, so the arithmetic becomes the
critical path. Same source, different bottleneck.

Fixing it means cheaper dequantisation: `__byte_perm`/`lop3` nibble
extraction, `half2` arithmetic to halve the operation count, or `dp4a`.
Not attempted yet.

## A single expert matvec is too small to measure

`q4_mlx_matvec` on one 1024x2048 expert reads 1.18 MB, which at roofline
is 0.7 us. Measured time was 13.3 us at every thread count from 32 to 512.

That flat profile is launch overhead, not memory: an A100 kernel launch
costs roughly 10 us. One launch per expert per matrix would spend 15 ms
per token on launches alone, which is why the fused kernels exist.

## Two hypotheses tested and rejected

**More threads per block.** Performance fell monotonically from 32 to 512
threads (428 -> 172 GB/s). There were already 8192 blocks for 108 SMs, so
parallelism was never short.

**More rows per block (4 instead of 1),** to give each thread several
independent loads. Measured 418.9 GB/s against 428.7 -- slightly worse.
Correctness held, so the change is sound; the hypothesis was not. Kept at
one row.

## Test-data bug worth recording

The first MoE correctness run reported `inf`. Two causes, both mine:

1. The error metric divided by per-element values that pass through zero.
2. The generated weights were ~100x too large: scale 0.01 and bias 0.05
   over 2048 columns gives gate outputs near 410, and `silu(410)*up(410)`
   is ~168,000 -- past f16's 65,504 maximum, so `acts` overflowed.

Fixed by scaling test weights by `1/sqrt(cols)`, which is what trained
weights actually look like, and comparing absolute error against the
output's own magnitude.

A kernel that is correct on real weights can still fail a test built on
unrealistic ones.

---

# CUDA generates text (2026-12-06)

Zeru runs on NVIDIA. Same checkpoint, same output as the Metal backend:

```
prompt: "The capital of France is"

' Paris.\n\nThe Louvre is a world-famous art museum in Paris.\n\nThe Eiffel Tower is'
```

Token ids match Metal exactly over 25 tokens:

    7785,15,187,187,510,6100,39798,310,247,1533,14,71,14919,1445,16064,
    275,7785,15,187,187,510,444,1648,293,20610

Two backends, two vendors, two instruction sets, one answer. That is the
check that matters -- it means the model math, the quantisation format and
the KV layout are all genuinely shared rather than coincidentally similar.

## Throughput

| | tok/s |
|---|---|
| Metal, M5 16 GB | ~89 |
| **CUDA, A100 80GB** | **143** (142.8 / 142.9 / 143.7 / 143.9) |
| MLX, M5, same model | ~155 |

Weight upload: 2.2 s for 3.9 GB.

## 1.6x for 12.4x the bandwidth

The A100 has 12.4x the memory bandwidth of the M5 (1607 vs 130 GB/s) and
returns 1.6x the tokens. That gap is the whole remaining opportunity, and
it is explained by two things already measured:

1. **Dequantisation is the bottleneck, not memory.** A control kernel
   reading the same bytes hits 1092 GB/s where the real kernel manages
   428. On the M5 these kernels were memory-bound; the A100's bandwidth
   advantage moved the limit onto the nibble-unpack arithmetic.

2. **Launch overhead dominates small kernels.** An A100 kernel launch
   costs ~10 us. A decode step issues roughly 290 launches, so ~2.9 ms per
   token goes to launches alone -- against the 7 ms a token actually takes.
   The M5's launch cost is far lower relative to its compute.

Neither is a design problem. Both are known, measured, and fixable:
cheaper dequantisation (`__byte_perm`/`lop3`, `half2` arithmetic), and
CUDA graphs to replay the decode step as one launch.

## Getting the model there

Uploading 3.9 GB from the laptop ran at 1.4 MB/s (~40 min). Downloading
the same file onto the A100 box directly from HuggingFace ran at ~137
MB/s and finished in under a minute.

Worth remembering for any future remote work: pull on the remote, do not
push from the client.

---

# CUDA graphs: 144 -> 155 tok/s (2026-12-06)

A decode step issues ~290 kernel launches. CUDA graphs capture that
sequence once and replay it with a single launch.

| | tok/s |
|---|---|
| Per-kernel launch (`ZERU_NO_GRAPH=1`) | 144.5 |
| **CUDA graph** | **155.1** |

**+7.3%**, measured with the same binary behind a flag so nothing else
differs. Output stayed byte-identical to Metal.

This is the optimisation the Metal backend cannot have: MTLCommandBuffer
refuses a second commit ("commit an already committed command buffer"),
verified earlier. CUDA graphs have no such restriction.

## What capture forced

A graph bakes argument VALUES in at capture time, so anything that changes
per token had to move into device memory and be read through a pointer:

- `embed_lookup` takes `token_ptr` instead of a `token` value
- `rope_inplace` and `kv_write` take `pos_ptr`
- `paged_attention_split` takes `seq_len_ptr`
- a new `advance_step` kernel writes the argmax result into the token
  slot and increments position, so the loop closes on device with no host
  round trip per token

That last one matters: without it the host would download the token and
upload it again each step, which would defeat replay entirely.

## My estimate was wrong

I predicted ~40% from graphs, on the grounds that ~290 launches at ~10 us
would be ~2.9 ms of a ~7 ms token. The real gain was 7.3%, so launches
were costing roughly 0.5 ms, not 2.9 ms.

The ~10 us figure came from timing a single isolated launch, which
measures round-trip latency. Launches issued back to back pipeline, so
their marginal cost is far lower. Measuring one launch does not predict
the cost of 290.

## Dequantisation optimisation: tried, reverted

The control kernel showed unpacking is the bottleneck (1092 GB/s reading
the same bytes vs 428 doing the real work), so the obvious fix was cheaper
unpacking: `__byte_perm` nibble extraction plus `half2` accumulation.

Result: **428.7 GB/s, exactly unchanged**, and the MoE chain's error rose
from 0.036% to 0.255% because an f16 accumulator loses precision over 2048
terms.

Reverted. Two lessons: a faster instruction sequence does not help if the
bottleneck sits elsewhere in the dependency chain, and f16 accumulation is
not free even when the inputs are f16.

The 428-vs-1092 gap is still open. It is not the unpack instructions
themselves.

## Where both backends stand

| | Metal (M5 16GB) | CUDA (A100 80GB) |
|---|---|---|
| Throughput | ~89 tok/s | **155 tok/s** |
| vs MLX on M5 (~155) | 0.57x | — |
| Output | identical | identical |

---

# The compiler (2026-12-06)

`zeruc` reads a checkpoint and emits a `.zeru` artifact. It replaces what
the engine hardcoded: `generate.rs` knew OLMoE had 16 layers and 64
experts and where every tensor lived.

## Compiling OLMoE

```
model: olmoe (16 layers, d_model 2048, 8/64 experts, vocab 50304)
  attention: 16 heads / 16 kv, head_dim 128, q/k norm
  quant: 4-bit, group 64
  norm_topk_prob: false

tape: 82 ops, tensor table: 163 entries
wrote /tmp/olmoe.zeru: 3.89 GB in 2.3s
```

Everything above was read from the checkpoint, including the two details
that previously had to be discovered by debugging wrong output:

- **`norm_topk_prob: false`** -- assuming true doubled every layer's
  output while still producing fluent English
- **q/k norm present** -- probed by looking for the tensor rather than
  inferred from the config, since not every family has it

## The format gained tensor references

`Op` had no way to say which weights it reads. The tape could describe the
order of operations but not what they operated on, so it could not drive a
real model.

v2 adds `Op::tensors: [TensorId; 3]` and a `TensorDesc` table carrying
offsets for weights, scales and biases separately -- three slots because a
MoE expert step needs gate, up and down. `Op` grew 48 -> 60 bytes, so
`FORMAT_VERSION` went to 2.

## Verified

`inspect` reads the artifact back and checks it:

```
header: VALID (version 2)
tape: 82 ops   (16 x AttnQkv/AttnCore/AttnOut/MoeRoute/MoeExpert, Embed, LmHead)
tensor table: 163 entries
  ExpertStack 48, Norm 33, QuantMatrix 80, QuantTable 2
all 163 tensors lie inside the 3.89 GB weights section
```

That last check is the one that matters: a tensor pointing past its
section would load fine and read whatever followed.

## It handles a model the engine cannot run

Given only Qwen3-30B-A3B's config, with no weights present:

```
qwen3_moe -- 48 layers, d_model 2048
  attention 32 heads / 4 kv (head_dim 128)     <- GQA, unlike OLMoE's MHA
  MoE 8/128 experts, ffn 768                   <- 128 experts, not 64
  norm_topk_prob true                          <- opposite of OLMoE
  expert bytes/token 1019 MB
```

Three structural differences from OLMoE, all read rather than assumed.

## A test corrected an earlier number

`expert_bytes_match_hand_calculation` computes Qwen3's per-token expert
cost from first principles and got 1019 MB, where BENCH.md had recorded
962 MB. The old figure counted scales but not biases; the MLX format is
asymmetric, so both are always present. The earlier number was 6% low.

Worth noting because that figure fed every tok/s ceiling estimate for
Qwen3 in this file. Those ceilings were 6% optimistic.

## Still missing

The runtime does not yet execute an artifact. Both backends still load
checkpoints directly, so this proves the compiler produces a correct and
complete description -- not that the runtime consumes it. That is the next
piece, and it is what finally delivers the cold-start claim the format was
designed around.

---

# Cleanup pass (2026-12-06)

Fixed four accumulated problems. Nothing user-visible changed: Metal,
streaming Metal and CUDA all still produce the same tokens.

## 1. Two artifact writers

`zeru-runtime` carried its own `Builder`, written before the compiler
existed so the loader had something to open. Its own comment said as much.
Two writers for one format diverge silently, so it was deleted. `zeruc` is
now the only thing that writes a `.zeru` file.

This also closed the loop for the first time: the loader now opens a real
compiler-produced artifact.

```
artifact: /tmp/olmoe.zeru (3.89 GB, 16 layers, 8/64 experts, ctx 2048)
open() min 8 us, median 9 us
```

**9 microseconds to open 3.89 GB**, cold cache, from a file the compiler
actually wrote. Previously this was measured against a synthetic artifact.

## 2. Benchmarks that measured cache instead of memory

`bench_moe`, `bench_q4` and `bench_attn` filled buffers with a single
repeated value, which the GPU caches. `bench_moe` produced the 114 GB/s
figure that stood in this file until a control measurement caught it; the
real number on checkpoint weights was 35.5 GB/s.

All three removed. `zeru-metal/src/bin/README.md` now states the rule and
lists which data source each remaining benchmark uses, so the mistake is
harder to repeat than to avoid.

## 3. A wrong number that fed other numbers

Qwen3's expert cost was recorded as 962 MB/token. It is 1019 MB: the
figure counted scales but not biases, and the MLX format is asymmetric.
Corrected where it appears, with the derived tok/s ceilings adjusted.

Found by a compiler test computing it from first principles rather than
restating the earlier arithmetic.

## 4. Dead code and lints

- `Placed` in the compiler: a design that did not survive
- `phases` in the runtime: belonged to the removed synth path
- per-crate `[profile.release]` sections, which a workspace ignores
- 24 clippy warnings -> **0 warnings, 0 errors**

## Verified after

| Check | Result |
|---|---|
| Tests | 89 passing |
| clippy | 0 errors, 0 warnings |
| rustfmt | clean |
| Metal generate | tokens unchanged |
| Metal streaming | tokens unchanged |
| CUDA generate | tokens unchanged |
| Compiler | 82 ops, 163 tensors, artifact well-formed |
| Loader on compiler output | 9 us cold |

## A trap caught during verification

Opening the artifact immediately after writing it measured 3256 us, not
9 us. The page cache was hot from the write. This is the same mistake
recorded earlier in this file, encountered again -- which is the argument
for keeping these notes.

---

# The runtime executes artifacts (2026-12-06)

The gap is closed. `run` maps a compiled `.zeru` file and generates from
it, producing the same tokens as the checkpoint path:

```
7785,15,187,187,510,6100,39798,310,247,1533,14,71
```

## Cold start: 8.06 s -> 2.4 ms

| Path | Startup |
|---|---|
| Checkpoint | 1.98 s parse + 6.08 s upload = **8.06 s** |
| **Artifact** | **2.4 ms** |

**3,400x.** Both measured cold, after evicting 6 GB through the page cache.

The checkpoint path parses 9,527 tensor descriptors and then issues a
separate GPU upload per tensor. The artifact path maps the file and binds
its whole weights section as ONE buffer with
`newBufferWithBytesNoCopy`; tensors become byte offsets into it. Nothing
is parsed, nothing is copied.

This is what the format was designed for and the first time it has been
demonstrated end to end.

## Throughput is unchanged

Alternating runs under identical conditions, 200 tokens each:

| | generate (checkpoint) | run (artifact) |
|---|---|---|
| 1 | 18.6 | 24.4 |
| 2 | 27.3 | 25.6 |
| 3 | 26.9 | 27.6 |

Statistically identical. Addressing weights by offset into one buffer
costs nothing against binding thousands of separate buffers.

**Note the absolute numbers: ~26 tok/s, not the ~89 recorded earlier in
this file.** The roofline still measures 126 GB/s, so the GPU is not
throttled; the machine simply has other work on it (an editor at 75% CPU
and two Python services). Comparisons made in the same session are valid;
the 89 figure was measured on an idle machine and is not comparable to
these.

## The bug this found

The first artifact run produced `5347,5347,5347,20291,...` -- the prompt's
second token repeating. Fluent-looking garbage, the usual signature of a
numerical fault.

Cause: the compiler **detected** q/k norm (`qk_norm: true`) and set the
flag on the op, but never **placed** the tensors. The artifact carried 163
tensors where 195 were needed, so the runtime had nothing to apply.

The count made it obvious once checked: 16 layers x 10 tensors + 3 is
exactly 163; with q/k norm it is 16 x 12 + 3 = 195.

Fixed by placing both norms and carrying them on a `Prefetch` op, since
three tensor slots per op cannot hold n1/q/k/v/o plus two norms. Now 98
ops over 195 tensors, and the output matches.

A flag that describes work the artifact does not contain is worse than no
flag: it makes the runtime believe it is doing something it cannot.

## What this delivers against the three goals

| Goal | Status |
|---|---|
| Fast cold start | **2.4 ms from a 3.89 GB artifact** |
| Big models in less memory | expert cache works (0.91 GB resident of 3.62 GB) but is not yet wired to the artifact path |
| Throughput | unchanged by the artifact; kernel work continues |

The second one is the remaining piece: `run` maps all weights, so it does
not yet stream experts. `generate_streaming` does that from a checkpoint.
Joining them is the next step.

---

# CUDA runs compiled artifacts (2026-12-06)

The artifact path now works on NVIDIA, producing the same tokens as the
checkpoint path and as the Metal backend:

```
7785,15,187,187,510,6100,39798,310,247,1533,14,71
```

## Startup

Both measured cold, after evicting 20 GB through the page cache:

| Path | Weight loading | Total wall |
|---|---|---|
| Checkpoint | 2.3 s upload | **5.67 s** |
| **Artifact** | **254 ms** | **0.52 s** |

**11x end to end**, 9x on the load step itself. Less dramatic than Metal's 3,400x, and the
reason is architectural rather than a shortcoming:

- Apple Silicon shares memory between CPU and GPU, so the Metal backend
  wraps the mapped weights with `newBufferWithBytesNoCopy` and binds them
  in 2.4 ms without copying anything.
- The A100 is discrete. 3.89 GB still has to cross PCIe. The artifact
  cannot avoid that transfer -- it can only make it ONE contiguous copy of
  bytes already in the right layout, instead of 9,527 separate uploads
  preceded by parsing a tensor index.

257 ms for 3.89 GB is about 15 GB/s, which is roughly PCIe gen4 x16 speed,
so the transfer is running at the bus limit. There is nothing further to
win here without keeping weights resident between runs.

## Throughput unchanged

146 tok/s from the artifact (145.8 / 146.7 / 146.4 over 300 tokens)
against 144-155 from the checkpoint path. Addressing
weights by offset into one buffer costs nothing versus thousands of
separate allocations.

## The same compiler bug appeared here

The first CUDA artifact run produced `5347,5347,5347,...` -- identical to
the first Metal artifact run, and for the same reason: the VM still had
the compiler build that set the q/k-norm flag without placing the
tensors. 163 tensors where 195 were needed.

Worth noting because it is a useful property of the design: the artifact
is the only thing that crossed between machines, and the same defect
produced the same wrong tokens on completely different hardware. A bug in
the compiler is a bug everywhere, which is the point of having one.

---

# Qwen3-30B-A3B: a second architecture (2026-12-06)

The compiler's real test: a model with nothing in common with OLMoE
except being MoE.

| | OLMoE | Qwen3-30B |
|---|---|---|
| Layers | 16 | **48** |
| Attention | MHA 16/16 | **GQA 32/4** |
| Experts | 64 | **128** |
| `norm_topk_prob` | false | **true** |
| Expert storage | one tensor per expert | **pre-stacked `switch_mlp`** |
| Checkpoint | one file, 3.9 GB | **four shards, 17.2 GB** |
| Tape | 98 ops, 195 tensors | **290 ops, 579 tensors** |

All read from the checkpoint, none assumed.

## Two things the compiler had to learn

**Sharded checkpoints.** The reader handled one file. Qwen3 is four,
with `model.safetensors.index.json` naming which tensor lives where.
`SafeTensors::open_dir` now reads that index and opens every shard, with
lookups routed to the owner.

**Pre-stacked experts.** OLMoE ships `mlp.experts.{e}.gate_proj`, one
tensor per expert, which the compiler concatenates. Qwen3 ships
`mlp.switch_mlp.gate_proj` with the experts already stacked. Probed in
the checkpoint rather than inferred from the model type, since the same
architecture can be exported either way.

## The bug, and the bug the fix caused

Qwen3's stacked tensors are THREE-dimensional: `[128, 768, 256]` is
expert, row, word. `place_quant` assumed two dimensions and read
`shape[0]` as the row count, getting 128 -- the expert count -- and a
column count of 6144.

The artifact loaded cleanly, bound all 48 layers, and generated nothing
but token 0.

First fix: flatten expert and row, recording `rows = 128 * 768`. Qwen3
then had plausible shapes, and the runtime divided by `n_experts` to
recover rows-per-expert. **That broke OLMoE**, whose per-expert tensors
already carry the right value -- it went from correct output to repeating
token 13521.

Correct fix: the compiler records **rows-per-expert** for every
`ExpertStack`, whichever layout the source used. A 3D tensor's leading
dimension is dropped; a 2D tensor is already right. The runtime uses the
value directly and never learns which layout the checkpoint had.

That is the division of labour the format is for: the compiler absorbs
the differences, the runtime sees one shape.

OLMoE verified correct on CUDA after the change.

## Disk discipline

Compiling Qwen3 three times while chasing this left three 17 GB artifacts
on the VM and filled a 247 GB disk to 100%. Each compile wrote to a new
filename to avoid destroying a working artifact mid-debug, which is
reasonable for a 4 MB output and not for a 17 GB one.

Rule: check free space before writing an artifact, and overwrite one path
rather than accumulating versions.

## Qwen3: three bugs, found by tracing rather than guessing

The artifact compiled, loaded in 876 ms, bound all 48 layers -- and
produced token 0 for every position. Three distinct causes, each found
only after the previous was fixed.

**1. 3D expert tensors.** Qwen3's stacked `switch_mlp.gate_proj` is
`[128, 768, 256]` -- expert, row, word. `place_quant` assumed two
dimensions and read the expert count as the row count.

**2. Per-head q/k norm.** Qwen3's `q_norm.weight` is `[128]`, one weight
shared across heads and applied to each head separately. OLMoE's is
`[2048]`, applied once across the whole projection. The OLMoE form
computes one mean-square over 4096 values instead of 32 separate ones and
reads a 128-element weight far out of bounds.

**3. BF16 scales.** This was the one producing NaN. Qwen3 stores scales
and biases as BF16; OLMoE uses F16. Both are 16 bits, split differently
(BF16: 8 exponent, 7 mantissa; F16: 5 and 10). The kernels read `__half`,
so most BF16 values land with an all-ones exponent field: NaN.

The compiler now converts BF16 to F16 when writing the artifact, so the
runtime and kernels stay single-format.

## What found it

Final output said only that something was wrong. Dumping intermediate
state said where:

```
QWEN3: after all layers  mean NaN  std NaN  non-finite 2048/2048
OLMOE: after all layers  mean +0.003116  std 0.208576  non-finite 0
```

Then per-layer:

```
L0 qb: 0/16 non-finite      <- attention fine
L0 attn_out: 0/16           <- still fine
L0 acts: 16/16 non-finite   <- MoE produced NaN
```

Attention clean, `acts` all NaN, so the fault was in `moe_gate_up_off`.
Checking the kernel's indexing proved it was in range, which left the
values themselves -- and the dtype column of the checkpoint index showed
BF16 against OLMoE's F16.

This is the same method that found the router bug on Metal: **compare
intermediate state, not final output.** Three times now it has gone
straight to the layer rather than circling.

## Qwen3-30B-A3B runs

```
prompt: "The capital of France is"
output: " Paris. Which of the following is a correct statement about
          the capital of France?"

prompt: "What is 2 + 2?"
output: " Also, can you explain how to add numbers step by step?"
```

Correct fact, coherent grammar, deterministic across runs. OLMoE
unaffected.

| | OLMoE | Qwen3-30B |
|---|---|---|
| Artifact | 3.89 GB | **17.17 GB** |
| Load and upload | 254 ms | **875 ms** |
| Tape | 98 ops, 195 tensors | **290 ops, 579 tensors** |
| Throughput | 155 tok/s | **52 tok/s** |

52 tok/s for a 30B model is consistent with the weight volume: Qwen3
reads 1019 MB of expert weights per token against OLMoE's 479, and has
three times the layers.

## What the compiler had to absorb

Six differences between the two models, every one read from the
checkpoint rather than assumed:

| | OLMoE | Qwen3-30B |
|---|---|---|
| Layers | 16 | 48 |
| Attention | MHA 16/16 | GQA 32/4 |
| Experts | 64 | 128 |
| `norm_topk_prob` | false | true |
| Expert storage | one tensor per expert | pre-stacked `switch_mlp`, 3D |
| q/k norm | `[2048]`, whole projection | `[128]`, per head |
| Scale dtype | F16 | **BF16** |
| Checkpoint | one file | four shards + index |

The runtime is unchanged between them. It reads a tape, binds tensors by
offset, and applies flags the artifact carries. That is the division of
labour the format exists for, and this is the first evidence it holds for
a model it was not designed around.

---

# Attention was 67% of a token (2026-12-07)

**Qwen3-30B: 52 -> 95 tok/s. OLMoE: 155 -> 265 tok/s.** Both 1.8x, from
one kernel. Output unchanged on both models.

## Profiling first, because guessing had failed

19.2 ms per Qwen3 token against a 0.63 ms bandwidth floor is 30x off.
Three previous attempts to explain that gap by reasoning were wrong, so
every kernel in the real decode path was timed with CUDA events:

| Kernel | us each | count | ms/token | % |
|---|---|---|---|---|
| **attention** | **268.3** | 48 | **12.88** | **67%** |
| qkvo proj | 26.6 | 192 | 5.11 | 27% |
| rmsnorm | 11.3 | 193 | 2.17 | 11% |
| moe gate+up | 35.8 | 48 | 1.72 | 9% |
| router topk | 27.7 | 48 | 1.33 | 7% |
| moe down | 23.6 | 48 | 1.13 | 6% |
| lm_head | 583.7 | 1 | 0.58 | 3% |

Attention dominated. The MoE kernels I had been optimising were 17%
combined.

(The column sums above 100% because isolated timing adds per-launch
overhead that overlaps in a real run. The ratios are the point.)

268 us per layer for 0.52 MB of KV is **822x off** the bandwidth limit.

## Two causes, and fixing either alone makes things worse

**Occupancy.** Every thread held `float acc[128]` and the reduction used a
32x128 float shared buffer: 32 KB of registers and 16 KB of shared per
block. An A100 has 256 KB of registers and 164 KB of shared per SM, so
that caps occupancy at a handful of blocks.

This is the same defect found on Metal, where cutting the reduction slots
from 32 to 8 gave 2x. It was never carried across to CUDA.

**Parallelism.** Decode has one query, so one block per head dispatches
32 blocks onto 108 SMs, and each then walks the whole sequence serially.

Fixing occupancy alone (one thread per output dimension, one block per
head) measured:

| ctx | old | new | |
|---|---|---|---|
| 128 | 212 us | 112 us | **1.9x faster** |
| 2048 | 393 us | 1663 us | **4.2x slower** |

Faster where there is little work, far slower where there is a lot --
exactly what too few blocks looks like.

## Both together

One thread per output dimension (accumulator is one register, shared
state is one float) AND the sequence split into chunks, with a merge pass
combining the partial online-softmax states:

| ctx | old | new | speedup |
|---|---|---|---|
| 128 | 211 us | 27.7 us | **7.6x** |
| 256 | 309 us | 41.0 us | **7.6x** |
| 512 | 315 us | 67.6 us | 4.7x |
| 1024 | 342 us | 120.8 us | 2.8x |
| 2048 | 392 us | 227.3 us | 1.7x |

Registers per block fall from 32 KB to about 1 KB, shared from 16 KB to
16 bytes.

## Current standing

| | before | after | roofline |
|---|---|---|---|
| Qwen3-30B | 52 tok/s | **95 tok/s** | 1577 |
| OLMoE | 155 tok/s | **265 tok/s** | 3350 |

Still 16x off the bandwidth limit on Qwen3. The next targets are visible
in the profile above: qkvo projections at 27% and the 870 kernel launches
per token.

---

# Batching: tested, and it does not help (2026-12-07)

A throughput analysis suggested testing whether the kernels get the weight
reuse that batching is supposed to provide. Two implementations of the
same packed-weight linear layer, on a 75 MB matrix (past the A100's 40 MB
L2, so every pass reaches HBM):

- **naive**: B independent passes, each rereading the matrix
- **tiled**: one pass loading each weight block once, applied to all B

| Batch | naive ms | tiled ms | speedup |
|---|---|---|---|
| 1 | 0.473 | 0.476 | 0.99x |
| 8 | 3.701 | 3.595 | **1.03x** |
| 16 | 7.388 | 7.216 | **1.02x** |

**No reuse at any batch size**, and the same result at 64, 128 and 256
threads per block. Time scales linearly with batch in both, exactly as if
the tiled version were also rereading the matrix.

## Why, and the bigger finding

Both kernels run at **~160 GB/s against a 1607 GB/s roofline** -- 10x off
before batching is considered. Reuse cannot show up when the kernel is
nowhere near bandwidth-bound in the first place: holding a weight block in
registers saves nothing if the arithmetic around it is the limit.

This matches the control measurement from earlier: a kernel reading the
same bytes and only XORing them reached 1092 GB/s where the real matvec
managed 428.

## MoE changes the batching arithmetic anyway

The analysis assumed a dense model, where B sequences share one set of
weights and reuse scales with B. Qwen3-30B activates 8 of 128 experts per
token, and different sequences pick different experts:

| Batch | Distinct experts touched | Weight reuse |
|---|---|---|
| 1 | 8.0 | 1.00x |
| 4 | 29.1 | 1.10x |
| 8 | 51.6 | **1.24x** |
| 32 | 111.8 | 2.29x |

At batch 8, eight sequences touch ~52 distinct experts rather than 8, so
batching mostly loads MORE weights rather than reusing them. The ideal
8x reuse of a dense model becomes 1.24x. This is the structural reason
production MoE servers invest in expert-parallel routing rather than
plain batching.

## A benchmark mistake worth recording

The first version used an 18.9 MB matrix, which fits in the A100's 40 MB
L2. Both kernels read from cache and the comparison measured nothing
about memory reuse. Fixed by growing the matrix to 75 MB.

Same class of error as the earlier repeated-value buffers: a benchmark
that does not reach the memory it claims to measure.

## What this redirects toward

Batching is not the next lever. The kernels are 10x off bandwidth at
batch 1, and that gap has to close first. The measured decomposition of a
Qwen3 token after the attention rewrite points at the Q/K/V/O projections,
which use the same matvec measured here.

---

# Matvec ablation: the vectorised loads were the problem (2026-12-07)

**Qwen3-30B: 95 -> 111.7 tok/s. OLMoE: 265 -> 307 tok/s.**

An Amdahl analysis predicted 113 tok/s if the matvec got 2.5x. It got 2x
in isolation, and the end-to-end result landed at 111.7.

## Reprofiling first

The 27% figure for the projections was measured BEFORE the attention
rewrite. After it, the decomposition is different:

| Kernel | ms/token | % of 10.53 ms |
|---|---|---|
| **qkvo projections** | **5.11** | **48.5%** |
| attention | 1.97 | 18.7% |
| rmsnorm | 2.17 | 20.6% |
| moe gate+up | 1.72 | 16.3% |
| moe down | 1.13 | 10.7% |

Attention fell from 67% to 18.7%; the projections rose from 27% to 48.5%.
Optimising against the stale profile would have aimed at the wrong target.

## The ablation

Four variants on the real Qwen3 shape, identical grid and block size,
each writing an observable result:

| Variant | GB/s | % roofline |
|---|---|---|
| load only (checksum) | **1293** | 80% |
| + unpack and scale | 776 | 48% |
| + dot, **uint4 loads** | **287** | 18% |
| + dot, **scalar loads** | **580** | **36%** |

Two findings:

**Memory is not the problem.** Loading alone reaches 80% of roofline, so
the access pattern is sound.

**The uint4 loads were costing 2x.** Loading four weight words at once
forces each thread to then visit four separate activation windows at
`x + (v<<3)` with `v = q*4 + j`. Those reads jump, so the warp stops
coalescing on the activations. One word per thread keeps consecutive
threads reading consecutive activation chunks.

Register check first ruled out the other hypothesis: 22-40 registers
across all four variants, zero spills. Not register pressure.

The same uint4 change was tried on Metal months ago and measured exactly
no gain. This explains why, and it was my own optimisation making things
slower in both backends.

## The fix that mattered more

Switching the matvec to scalar loads alone moved Qwen3 from 95 to 96
tok/s -- a 2x kernel speedup buying 1%.

The reason: the runtime was launching these kernels with **32 threads**
while the ablation had used 64. Sweeping both:

| q4 threads | MoE threads | tok/s |
|---|---|---|
| 32 | 32 | 98.9 |
| 64 | 64 | 111.5 |
| **128** | **64** | **112.5** |
| 256 | 64 | 112.3 |

Flat from 128 to 256 on the matvec. Defaults set to 128/64.

A kernel improvement is worth nothing if the launch geometry wastes it.
Benchmarking the kernel in isolation at 64 threads while production ran
32 hid that completely.

## Standing

| | before today | now | roofline |
|---|---|---|---|
| Qwen3-30B | 52 | **111.7** | ~1150 |
| OLMoE | 155 | **307** | ~3350 |

2.1x on Qwen3 across today's two changes. Still ~10x off bandwidth, and
the next profile should be taken fresh rather than reused.

---

# Fresh trace at production geometry (2026-12-07)

**Qwen3-30B: 111.6 -> 122.2 tok/s. OLMoE: 307 -> 332.**

Reprofiled at the settings the runtime actually uses (q4 128 threads, MoE
64), with dense and routed projections separated.

## The trace

8.96 ms per Qwen3 token:

| | ms/token | % |
|---|---|---|
| rmsnorm (193 launches) | 2.17 | 24.3% |
| attention | 1.97 | 21.9% |
| **routed: topk** | **1.33** | **14.8%** |
| routed: gate+up | 1.33 | 14.8% |
| cast f32->f16 (144 launches) | 1.18 | 13.2% |
| routed: down | 0.98 | 11.0% |
| dense: k/v proj | 0.98 | 11.0% |
| dense: q proj | 0.84 | 9.3% |
| dense: o proj | 0.84 | 9.3% |
| routed: router mv | 0.49 | 5.5% |
| routed: reduce | 0.39 | 4.4% |
| lm_head | 0.34 | 3.8% |

**Dense 2.65 ms, routed 4.52 ms**, as asked. But the informative split was
elsewhere: the top-k selection costs as much as the entire gate+up
matmul while touching 512 bytes.

## 1,156 launches per token

Counting them explains the shape of the trace:

| Kernel | launches/token |
|---|---|
| rmsnorm | 193 |
| q/k/v proj | 144 |
| **cast** | **144** |
| q/k norm | 96 |
| rope | 96 |
| everything else | 483 |

rmsnorm + topk + reduce + cast is **5.07 ms, 57% of the token**, for
kernels that do almost no arithmetic. At ~8 us per launch on an A100,
these kernels ARE their launch cost.

## Two fixes

**Fused the cast (111.6 -> 116.3).** The matvec wrote f32 and a separate
kernel converted it to f16: 144 launches to move 4 KB. `q4_matvec_off_h`
writes `__half` directly from a reduction that has already happened.

**Rewrote the router top-k (116.3 -> 122.2).** The old kernel ran k
sequential passes, each ending with ONE thread scanning 128 shared slots
while 127 waited at a barrier. The new one gives each thread an expert
and reduces with `__shfl`, so a pass is a warp reduction.

## The bug the rewrite introduced

The new top-k owns experts by thread id. The runtime launched 64 threads.

OLMoE has 64 experts, so every expert was owned and output stayed
correct. Qwen3 has 128, so experts 64-127 were never examined -- and it
produced fluent but wrong text.

The old kernel strided (`for i = tid; i < n; i += tcount`) and worked at
any thread count, which is why the thread count had never mattered.

Fixed by launching `n_experts` rounded to a power of two, AND by making
the kernel write a poison value rather than truncate silently when given
too few threads. A kernel that quietly computes a subset is worse than
one that fails.

## Against the decision thresholds

| Target | Needed | Status |
|---|---|---|
| 120 tok/s | save 0.62 ms | **met: 122.2** |
| 130 tok/s | save 1.26 ms | not yet |

Remaining targets from the same trace: rmsnorm at 2.17 ms over 193
launches is now the largest single line, and `rmsnorm_batch_off` is
written but not yet wired in.

---

# Batched q/k norm (2026-12-07)

**Qwen3-30B: 120.4 -> 124.5 tok/s. OLMoE: 332 -> 342.**

## Only 48 of 193 norms can batch

Per Qwen3 layer:

| | feeds | batchable |
|---|---|---|
| norm1(x) | q/k/v projections | no |
| **q_norm(q)** | attention | **yes** |
| **k_norm(k)** | attention | **yes** |
| norm2(x) | router and experts | no |

q_norm and k_norm both read projections of the same `norm1(x)` and
neither feeds the other. norm1 and norm2 sit on opposite sides of the
attention block and its residual add, so they cannot join anything.

**48 launches removed of 193, 25%.** The remaining 145 are serially
dependent and batching them would change the result.

## The saving is the launch, not the work

11.26 us per RMSNorm includes reading 4096 halves, reducing, and writing.
Batching two launches into one removes a launch; the GPU work is
unchanged. Measured end to end: **+4.1 tok/s**, which is 0.27 ms per
token against the 0.54 ms that pure launch cost would have given.

So roughly half the per-call time was launch and half was work -- worth
knowing before extending this to anything else.

## Acceptance test

Each head given a distinct magnitude and a scaled nonzero offset, so a
sum of squares shared across heads could not pass. Result: **bit-identical**
to separate launches.

Building that test took two corrections of its own:

- A linear magnitude spread gave only 2.2x variation between head 0 and
  head 31. Too flat to catch a cross-head sum.
- Switching to a 100x geometric spread still gave only 4.1x, because a
  FIXED offset dominates the small heads. Scaling the offset with the
  magnitude gave **4,705x**.

A guard that the test data is actually discriminating is worth as much as
the comparison itself. Equal-valued inputs would have passed every
version of this.

## Running total today

| | start | now |
|---|---|---|
| Qwen3-30B | 52 | **124.5** |
| OLMoE | 155 | **342** |

2.4x on Qwen3. The 130 tok/s threshold needs 0.36 ms more.

---

# Fresh trace, and a failed experiment (2026-12-07)

**Qwen3-30B holds at ~124 tok/s.** No gain this round; recording what was
tried and why it did not work.

## The profiler was measuring kernels that no longer run

Before choosing a target, the profiler had to be fixed: it still timed
the separate cast (now fused into the matvec) and the unbatched q/k norm.
Its sum against the real token time fell from **151% to 127%** once
corrected, which is itself evidence the two fixes landed.

Corrected trace, 8.13 ms/token:

| | ms/token | % |
|---|---|---|
| attention | 1.97 | 24.2% |
| **routed: gate+up** | **1.33** | **16.3%** |
| rmsnorm (n1, n2, final) | 1.09 | 13.4% |
| routed: down | 0.98 | 12.1% |
| dense: k/v proj | 0.98 | 12.1% |
| dense: q proj | 0.84 | 10.3% |
| dense: o proj | 0.84 | 10.3% |
| routed: topk | 0.64 | 7.9% |
| routed: router mv | 0.49 | 6.0% |
| qk norm (batched) | 0.44 | 5.4% |

Dense 2.65 ms, routed 3.83 ms.

## Why gate+up was chosen

| | measured | at roofline | off by |
|---|---|---|---|
| gate+up | 27.65 us | 8.8 us | **3.1x** |
| attention | 40.96 us | 0.33 us | 126x |

Attention is further off but moves 0.52 MB; it is latency-bound, not
bandwidth-bound, and was already rewritten once today. gate+up moves
14.16 MB per layer with a clear ceiling.

Thread count was swept first and 64 is already optimal (123.4 at 32,
126.5 at 64, 121.8 at 128, 110.1 at 256), so the geometry was not the
problem this time.

## What was tried: staging activations in shared memory

Every block in a layer reads the SAME d_model activations. The traffic
arithmetic looked compelling:

```
6144 blocks x 4 KB of activations = 25.2 MB
weights for the same layer        = 14.2 MB
```

Activation traffic exceeded weight traffic, and it is one 4 KB vector
re-read 6144 times. Staging it once per block into shared memory should
have removed most of that.

**Measured 126.5 -> 110.4 tok/s. Reverted.**

The staging loop costs more than it saves. A block loads all 2048
activations in order to do 256 words of work -- at 64 threads that is 32
staging loads per thread for 4 words of real work. And the activations
were already resident in L2 precisely BECAUSE 6144 blocks read them, so
the global reads were cheap to begin with.

Counting bytes moved is not the same as counting time spent. A re-read
that always hits cache is not traffic.

## Standing

| | start of today | now |
|---|---|---|
| Qwen3-30B | 52 | **124** |
| OLMoE | 155 | **342** |

The remaining targets are harder than the ones already taken: attention
is latency-bound at 0.52 MB, gate+up is 3.1x off with no obvious lever
left, and 145 of the 193 rmsnorm calls are serially dependent.

---

# nsys reconciliation, and barrier-bound attention (2026-12-07)

**Qwen3-30B: 124 -> 130.1 tok/s. OLMoE: 342 -> 358.**

## The 127% was my profiler, not overlap

nsys over a 51-token window, 47,740 kernel launches:

```
sum of kernel durations:  430.59 ms
union of GPU-active:      430.59 ms      overlap factor 1.00x
first-to-last span:       490.06 ms
GPU idle within span:      59.47 ms      12.1%
```

**Zero overlap.** Every kernel runs alone, so the excess in my isolated
profiler was pure measurement error: timing a kernel in a loop with its
own sync charges each call a full launch-and-sync round trip.

| kernel | my profiler | nsys | overstated |
|---|---|---|---|
| **attention** | 40.96 us | **9.25 us** | **4.4x** |
| router topk | 13.31 us | 8.52 us | 1.6x |
| q proj | 17.41 us | 13.82 us | 1.3x |
| rmsnorm | 11.26 us | 8.45 us | 1.3x |
| moe gate+up | 27.65 us | 23.85 us | 1.2x |
| moe down | 20.48 us | 20.40 us | 1.0x |

The true per-token picture from nsys, 936 launches per token:

| kernel | % of GPU time |
|---|---|
| q4_matvec_off | 17.1% |
| q4_matvec_off_h | 16.4% |
| moe_gate_up_off | 14.6% |
| moe_down_off | 12.5% |
| rmsnorm_off | 10.5% |
| paged_attention_fast | 5.7% |
| router_topk | 5.2% |

Matvec kernels are 33.5% combined, MoE 27.1%, attention only 9.2% -- not
the 24% my profiler claimed. Two of today's decisions were made against
inflated attention numbers.

## ncu needs root here

`ERR_NVGPUCTRPERM`: GPU performance counters require elevated permission
on the driver. The scaling measurement below gives the same distinction
the counters would have.

## Attention was barrier-bound

Duration against context length, which separates the hypotheses directly:

| ctx | KV MB | 128-thread us | GB/s |
|---|---|---|---|
| 64 | 0.13 | 21.5 | 6.1 |
| 256 | 0.52 | 41.0 | 12.8 |
| 1024 | 2.10 | 120.8 | 17.4 |
| 4096 | 8.39 | 441.3 | **19.0** |

Duration scales with KV bytes, so it is not latency-bound. But bandwidth
**saturates at 19 GB/s**, 1.2% of roofline, so it is not bandwidth-bound
either.

The cause is in the kernel structure: with head_dim 128 the block is four
warps, and combining their partial dot products needs a `__syncthreads()`
every sequence position -- plus a second before the next iteration
overwrites the shared slot. At context 4096 that is **1024 serialised
barriers per block**.

## One warp per (head, chunk)

At 32 threads the entire reduction is `__shfl_xor` within a warp: no
barrier, no shared memory. Each thread owns head_dim/32 = 4 output
dimensions in registers instead of one. The chunk count rises to keep the
grid filling 108 SMs.

| ctx | 128-thread | warp | speedup | warp GB/s |
|---|---|---|---|---|
| 256 | 41.0 us | 31.7 us | 1.3x | 16.5 |
| 1024 | 120.8 us | 39.9 us | 3.0x | 52.5 |
| 2048 | 227.3 us | 54.3 us | 4.2x | 77.3 |
| 4096 | 441.3 us | **77.8 us** | **5.7x** | **107.8** |

Bandwidth now rises with context instead of flattening, which is what
removing the serialisation should look like.

End to end: 130.1 tok/s at 200 generated tokens, 126.4 at 500.

## Running total

| | start of today | now |
|---|---|---|
| Qwen3-30B | 52 | **130** |
| OLMoE | 155 | **358** |

2.5x on Qwen3. The nsys breakdown says the next target is the matvec
kernels at 33.5% combined, not attention.

---

# Trace reporting replaces the hand-rolled profiler (2026-12-07)

`trace_report` reads an nsys CSV export. Acceptance test against the
reference trace, reproducing all three figures exactly:

```
sum of kernel durations       430.59 ms
kernel-active (union)         430.59 ms
idle within span               59.47 ms  (12.1% of elapsed)
first-to-last span            490.06 ms
```

Every percentage now names its denominator, because the two differ by
the idle fraction and that is enough to change a decision.

## Fresh baseline at 128.5 tok/s

51 tokens, 936 launches each, 8.341 ms kernel-active and 9.554 ms elapsed
per token:

| kernel | n/token | us/token | avg us | % active | % elapsed | grid x blk |
|---|---|---|---|---|---|---|
| q4_matvec_off | 105 | 1445.6 | 13.82 | 17.3% | 15.1% | 2048x1x1 128 |
| q4_matvec_off_h | 155 | 1385.0 | 8.92 | 16.6% | 14.5% | 4096x1x1 128 |
| moe_gate_up_off | 52 | 1234.5 | 23.85 | 14.8% | 12.9% | 768x8x1 64 |
| moe_down_off | 52 | 1057.0 | 20.42 | 12.7% | 11.1% | 1024x8x1 64 |
| rmsnorm_off | 105 | 884.4 | 8.45 | 10.6% | 9.3% | 1x1x1 256 |
| router_topk | 52 | 441.2 | 8.52 | 5.3% | 4.6% | 1x1x1 128 |
| rope_inplace | 104 | 379.4 | 3.67 | 4.5% | 4.0% | 8x1x1 256 |
| paged_attention_warp | 52 | 375.5 | 7.25 | 4.5% | 3.9% | 32x8x1 32 |

| group | ms/token | % kernel-active | % elapsed |
|---|---|---|---|
| **matvec** | **2.831** | **33.9%** | **29.6%** |
| moe | 2.493 | 29.9% | 26.1% |
| rmsnorm | 1.092 | 13.1% | 11.4% |
| attention | 0.669 | 8.0% | 7.0% |
| router | 0.441 | 5.3% | 4.6% |

Attention is now 8% of kernel-active time, down from the 24% my old
profiler claimed before the warp rewrite -- and it was never 24%.

## Getting there took three attempts

The nsys SQLite file looked like the obvious input, and reading it
without a dependency took two failed tries: the column layout is not
stable across nsys versions, and a hand-written b-tree walker returned
one row of StringIds because it did not follow overflow pages.

`nsys stats --report gputrace --format csv` gives the same data in a
format that does not need any of that, including grid and block
dimensions the SQLite path would have needed more work to recover.

Worth recording: the report name is `gputrace`, not `cuda_gpu_trace`,
and `QdstrmImporter` has to be invoked by full path on this host because
nsys cannot find its own importer.

## Target for the next pass

130.1 -> 140 tok/s needs 0.544 ms/token. Against 29.6% of elapsed time in
matvec, that is a 1.27x combined matvec speedup, assuming nothing else
changes.

---

# Matvec: lop3 unnecessary, hoisting the activation sum fails (2026-12-07)

**No gain. Qwen3 holds at 129.5 tok/s.** Both candidate optimisations
tested and rejected on measurement.

## The compiler already emits lop3

Inspecting the SASS before writing anything, as suggested: the unpack
expression already compiles to **15 LOP3.LUT** instructions. Writing
`lop3` by hand would produce the same code, so that benchmark was skipped
entirely.

## What the SASS actually showed

Instruction mix in the `q4_matvec_off` loop, 256 instructions total:

| op | count |
|---|---|
| **FADD** | **47** |
| IMAD | 27 |
| IADD3 | 21 |
| ISETP | 20 |
| SHF | 11 |
| LOP3 | 10 |
| I2F | 10 |

FADD dominates, and most of it is the activation sum. The quantised dot
expands as

```
sum((nibble*scale + bias) * x) = scale*sum(nibble*x) + bias*sum(x)
```

and `sum(x)` depends only on the activations. Every row recomputed it:
4096 rows x 2048 columns is **8.4M redundant adds per projection**.

## Hoisting it made things slower

Precomputing per-group sums once per layer and adding the bias
contribution as one multiply-add per group:

| | FADD | total instructions |
|---|---|---|
| original | 47 | 264 |
| hoisted | 38 | **464** |

| shape | original | hoisted | |
|---|---|---|---|
| 4096 x 2048 | 17.41 us | 18.43 us | **0.94x** |
| 2048 x 4096 | 17.41 us | 19.46 us | **0.89x** |

Plus 8.19 us per layer for the group sums themselves. Numerically
correct -- max relative difference 3e-5 -- and reverted.

The reason is visible in the structure: the inner-loop FADDs run in
parallel across 128 threads, while the per-group epilogue runs on thread
0 alone with 127 waiting. **Instruction count is not cost when the
instructions removed were parallel and the ones added are serial.**

That is the third optimisation today whose arithmetic looked sound and
whose measurement did not: uint4 loads (no change, worse precision),
shared-memory staging (126.5 -> 110.4), and this.

## Where the matvec stands

2.831 ms/token, 29.6% of elapsed time, and the two obvious levers are
spent. The remaining idea from the ablation -- two rows per block to
reuse the activation reads -- is untested, but the shared-memory result
suggests the activations are already cheap from L2.

---

# Residual-norm fusion, and the timing mismatch resolved (2026-12-07)

**Qwen3-30B: 128.5 -> 131.4 tok/s.**

## The two numbers could not both be right

2.831 ms of matvec at 29.6% of elapsed implies 9.564 ms/token, i.e.
104.6 tok/s -- but the measured rate was 129.5. Measuring both directly:

| | ms/token | tok/s |
|---|---|---|
| unprofiled, 50 tokens | 7.78 | 128.5 |
| **profiled, same window** | **9.53** | **104.9** |
| kernel-active, traced | 8.343 | — |

nsys costs **1.75 ms/token**, and 9.564 was the profiled figure.

Worse, **kernel-active (8.343 ms) exceeds unprofiled elapsed (7.78 ms)**,
which is impossible: tracing inflates the kernel durations themselves by
at least 7%, not just the gaps between them. Two traces at different
times agree at 8.343 ms precisely because both are traced.

So the honest statement is: matvec is 33.9% of kernel-active time, which
is **about 2.64 ms of real time**, and 140 tok/s needs a **1.32x** matvec
speedup. Shares from a trace are usable; absolute milliseconds from one
are not.

## 95 fusable pairs

A residual add immediately followed by the RMSNorm of its result:

| pair | count/token |
|---|---|
| accum_scaled -> rmsnorm(norm2) | 48 |
| moe_reduce -> rmsnorm(norm1) of the next layer | 47 |

The 145 serially dependent norms cannot be BATCHED for exactly the reason
they can be FUSED: each needs what its predecessor produced.

## One fused, one not

| | separate | fused | |
|---|---|---|---|
| accum + norm | 3.23 + 8.45 = 11.68 us | **9.17 us** | **1.27x** |
| reduce + norm | 3.90 + 8.45 = 12.35 us | **13.94 us** | **0.89x** |

Fusing both gave 128.5 -> 129.0 tok/s, which is nothing: the first saved
2.51 us x 48 and the second lost 1.59 us x 47.

The reason is in the launch geometry. `moe_reduce` runs on **8 blocks** of
independent work; the norm must be **1 block** because it reduces across
all of d_model. Fusing forced the reduce down to one block and it lost
more than the launch saved.

Keeping only the attention-residual fusion: **131.4 tok/s**.

Fusion is not free when the producer is wider than the consumer.

## Standing

| | start of today | now |
|---|---|---|
| Qwen3-30B | 52 | **131.4** |
| OLMoE | 155 | **357** |

2.5x on Qwen3. The 140 target needs 0.58 ms more against a matvec that
has now resisted three separate attempts.

---

# Two replicas, one per A100 (2026-12-07)

**261.0 tok/s aggregate, 99.4% of linear scaling, p99 latency +0.33%.**

## Decode was hiding behind prefill

The old timer started before the prompt and divided by every token,
folding a 28 ms prefill into a 0.4 s run. Timing each step separately:

| 50-token run | tok/s |
|---|---|
| end-to-end (what we reported before) | 128.9 |
| **decode only** | **138.7** |

Both are true; they answer different questions. End-to-end is what a
short request costs. Decode is what a user waits per token once
generation starts, and it is the number a server is judged on. At 300
tokens the prefill amortizes and the two converge (131.3).

## One replica per GPU

Not one stream split across two GPUs -- two independent generators, the
server case. `ZERU_DEV` picks the device.

| | tok/s |
|---|---|
| solo, 3 runs | 131.27 / 131.06 / 131.89 |
| **solo median** | **131.27** |
| concurrent, 6 replicas across 3 trials | 130.7 129.8 131.5 129.5 130.8 131.3 |
| **concurrent median per replica** | **130.71** |
| **median aggregate** | **261.03** |

**1.989x on two GPUs. 0.43% per-replica loss.**

| latency | solo | concurrent | |
|---|---|---|---|
| p50 | 7.627 ms | 7.658 ms | +0.40% |
| p99 | 8.187 ms | 8.215 ms | +0.33% |

Both replicas emitted bit-identical token streams.

Overlap was verified, not assumed: wall-clock stamps show the two
processes starting 0.12 ms apart and ending 71 ms apart across a 4.0 s
run. Earlier numbers would be worthless if one replica had been running
alone while the other still uploaded 17 GB.

## Why it scales

Each replica holds its own 17.17 GB of weights on its own card. There is
no shared tensor, no collective, no interconnect traffic -- the only
contention is the host (PCIe during load, and one CPU thread per replica
issuing launches). Decode is memory-bandwidth bound per card, and the
cards have separate memory systems.

So this measures something real but modest: that Zeru's per-process state
is genuinely self-contained. The honest caveat is that **two replicas
on two GPUs is the easy case.** It does not test batching, which is
where server throughput actually comes from -- 261 tok/s is two users at
131, not 261 for one.

Headroom: 17.2 GB used of 80 GB per card. 62 GB idle per GPU is the
argument for batching, not for more replicas.

## Standing

| | start of today | now |
|---|---|---|
| Qwen3-30B, 1 GPU decode | 52 | **131.3** |
| Qwen3-30B, 2 GPU aggregate | — | **261.0** |
| OLMoE, 1 GPU | 155 | **357** |

---

# A home for artifacts, and a Linux build that is checked in (2026-12-07)

Two failures from the two-replica run, fixed at the root.

## Compiling Qwen3 cost 105 s and 17 GB, and we kept losing it

The artifact had no home. It was written wherever the caller pointed --
usually inside the checkout, beside `target/` -- so a disk cleanup took
it and the next benchmark rebuilt it from the checkpoint.

`ZERU_MODEL_DIR` now names a persistent directory, and `zeruc <dir>`
with no output path keys the artifact by **checkpoint digest,
quantization, max_seq and `FORMAT_VERSION`**. A `cargo build` changes
none of those, so it reuses the model.

**The hit has to be cheap, and at first it was not:**

| `zeruc model-qwen3` | |
|---|---|
| miss (compiles) | 111.3 s |
| hit, first attempt | **13.6 s** |
| hit, after reorder | **0.002 s** |

13.6 s was almost entirely `sys`: `SafeTensors::open_dir` mapped all four
shards before the store was consulted. A hit needs none of that, so the
store is now answered from `config.json` and directory metadata alone.
That shortcut is only safe while the config-derived key matches the one
`Arch` would produce, so a test asserts they agree on both model configs.

## Only finished builds get a name

Compile to `.<name>.<pid>.partial` beside the destination, **validate the
header, then `rename`** -- atomic, same filesystem. A compile that dies
leaves a temp file, never an artifact that opens and produces garbage.

`is_complete` parses the header rather than calling `exists()`, because
the file the full disk left behind existed and was useless.

## Two writers, one build

An `O_EXCL` lock per artifact. The loser waits, then finds a hit. The
holder's pid is recorded so a lock from a crashed process is broken via
`kill(pid, 0)` instead of waiting out the timeout.

**A real bug the live race exposed:** `std::process::exit` does not run
destructors, so the first failing compile left its lock behind. Every
error path after the lock is taken now releases it explicitly.

## The space check earned itself immediately

The racing compile asked for `--force`:

```
refusing to compile: need 18.2 GB (17.2 artifact + 1.1 scratch),
11.1 GB free on /home/zyora/zeru-models
```

Correct and non-obvious: replacing an artifact needs room for both copies
at once. Previously this filled the disk at 96% and took unrelated work
with it.

`free_bytes` shells out to `df -Pk`. A hand-bound `statvfs` was tried and
**returned `u64::MAX`** -- macOS packs 32-bit block counts into a 64-byte
struct, Linux uses 64-bit. A wrong answer defeats the whole point of a
preflight, and the overflow in `need + SCRATCH` that hid behind it was
caught by the test that exercised it.

## Cleanup is explicit

`--list`, `--prune` (dry run by default, `--yes` to act, `--keep N`), and
`--pin` for the benchmark artifact. Verified in a throwaway store: a
pinned artifact survives `--prune --yes`.

## The Linux build was never reproducible

The real cause of `package ID specification 'zeru-compile' did not match
any packages` was not the missing member -- it was that
**`Cargo-linux.toml` was never tracked by git.** It existed only on the
A100 box, so no checkout could reproduce the Linux build.

It is now tracked, with `zeru-compile` included (it has no Metal
dependency; the exclusion was never necessary), and
`./scripts/build-linux-a100 --check` prints the resolved toolchain, GPU
arch, workspace members, model dir and commit, then proves the binaries
work. **It needs no checkpoint and no GPU**, so it catches a missing
workspace member in seconds rather than after a 17 GB download.

## Still true afterwards

Both replicas load the *same* on-disk artifact while keeping their own
GPU allocations:

| | tok/s |
|---|---|
| dev 0 | 133.7 |
| dev 1 | 131.8 |
| **aggregate** | **265.5** |

Bit-identical output. 23 tests pass on both hosts.

---

# Dense models run (2026-12-07)

**TinyLlama-1.1B generates coherent English at 371.6 tok/s decode.**

```
prompt:  "Hello, my name is"
output:  " [Your Name] and I'm a [Your Job] and I'm excited
          to be a part of the [Your"
```

That is a small instruct model doing what it does. Before the fix the
same artifact emitted `97818, 8503, 92404, ...` -- finite, never NaN, and
completely wrong.

## Dense is "no experts", not a second code path

A dense FFN has the same shape as one stacked expert, so it reuses
`place_expert_stack`, and the MoE kernels run unmodified over a single
slot by pre-loading `sel = [0]`, `selw = [1.0]`. One path to keep
correct, one to keep fast.

| | 1 GPU decode |
|---|---|
| TinyLlama-1.1B (dense, GQA 32/4) | **371.6 tok/s** |
| Qwen3-30B (MoE) after the change | **139.3 tok/s** |

Qwen3 was 138.7 before, so dense support cost the MoE path nothing.

## Six refusals, each one a model we would otherwise mis-run

Everything below produces *plausible* output when ignored, which is the
expensive kind of wrong. Verified against real checkpoints, not guessed:

| refused | found in |
|---|---|
| additive q/k/v projection bias | Qwen2.5-0.5B |
| sandwich norms | gemma-2-9b, gemma-3-1b |
| enabled sliding window | gemma-2, gemma-3 |
| logit softcapping | gemma-2 |
| `query_pre_attn_scalar != head_dim` | gemma-2-27b (144), gemma-3-27b (168) |
| llama3 rope scaling | Llama-3.2-1B |

Qwen2.5 is the one that proves the point. It compiled, ran at 429 tok/s,
and emitted garbage, because `q_proj.bias` -- a *different* tensor from
the `q_proj.biases` every quantised matrix carries -- was silently
dropped. Nothing was NaN at any layer.

## Three bugs the real checkpoints exposed

**A guard that refused everything.** The sandwich-norm probe ran against
a test prober that answers yes to every tensor name, so every model
looked like Gemma 2. Scoped to Gemma.

**A guard that refused a working model.** Qwen2.5 ships
`sliding_window: 32768` with `use_sliding_window: false` -- declared but
switched off. Refusing on the field's presence rejected a model that is
plain full attention.

**A header the validator rightly rejected.** The compiler wrote
`n_experts_active: 1` for dense against `n_experts: 0`. `Arch` keeps
`n_active = 1` internally so per-token byte counts stay right; that
convention must not reach the artifact. The format already said "0 for
dense models" and the validator caught it.

## Mixed precision

TinyLlama quantises everything except `embed_tokens`, which stays BF16.
That is a common MLX layout, so the embedding may now be full precision
(its lookup degrades to a row copy) while any other unquantised tensor is
refused -- an unquantised matmul weight needs a kernel we do not have.

## Standing

| | before today | now |
|---|---|---|
| Qwen3-30B, 1 GPU | 52 | **139.3** |
| Qwen3-30B, 2 GPU | — | **261.0** |
| OLMoE | 155 | **357** |
| TinyLlama-1.1B dense | *refused* | **371.6** |

Dense unlocks Llama, Mistral, Qwen2-without-bias and Gemma 1 in
principle. Gemma 2 and 3 need sandwich norms, sliding-window attention
and softcapping before they can run at all.

---

# Pinned transfer overlaps compute; pageable does not (2026-12-07)

Step one of expert streaming: prove a host-to-device copy can hide behind
the prefetch window. If it cannot, every later point on the
throughput-vs-memory curve would be blamed on PCIe when the real cause
was the staging buffer.

256 MB against 220 kernel launches on an A100 80GB PCIe:

| source | bandwidth | hidden behind compute |
|---|---|---|
| **pinned** (`cuMemHostAlloc`) | **26.70 GB/s** | **98.6 / 99.0 / 100 %** |
| pageable (`Vec<u8>`) | 18.10 GB/s | 3.2 / 4.0 / 1.9 % |

Three runs each. Together with the kernel, the pinned copy costs
**289.58 ms against 289.43 ms for the kernel alone** -- 10 ms of transfer
for 0.15 ms of wall clock.

**Pageable memory serialises.** The driver cannot DMA from pageable
pages, so it stages through its own pinned buffer and the copy orders
against the null stream. It is also 32% slower outright. 26.70 GB/s is
close to the ~25 GB/s a PCIe Gen4 x16 link delivers in practice, so the
pinned path is at the hardware limit, not a software one.

Two details that decide the result, both easy to get wrong silently:

* streams are created `NON_BLOCKING`, or they implicitly synchronise
  with the null stream and serialise anyway
* the staging buffer is allocated once and reused -- pinning is a slow
  syscall and constrains the OS's paging

## What it means for the curve

A Qwen3 token reads 1.02 GB of expert weights. At 26.70 GB/s that is
**38 ms**, against the 7.1 ms a token currently takes. So streaming every
expert from host RAM on every token is roughly **5x slower** than holding
them resident -- transfer, not compute, would set the pace.

The prefetch window alone does not close that gap. What makes streaming
viable is reuse: experts are selected per token, and a cache that keeps
the hot ones resident turns most tokens into hits. The curve is therefore
a measurement of the *cache*, not of PCIe, and this test exists so the
difference is attributable.

Four driver entry points were added: `cuMemHostAlloc`, `cuMemFreeHost`,
`cuMemcpyHtoDAsync_v2`, `cuStreamWaitEvent`.

**Correction to an earlier assumption:** the 140.6 tok/s decode path does
*not* use CUDA graphs. `run.rs` issues 21 explicit launches per layer.
Graphs exist in `device.rs` and commit `6eecf28` measured 144 -> 155
tok/s, but that was the older hand-written generator, not the
artifact-driven path. So dynamic prefetch has no graph capture to work
around -- and the per-launch overhead graphs would remove is still being
paid.

---

# Real routing from Qwen3, and LFU beats LRU by a lot (2026-12-07)

The cache simulator had only ever run on a *modelled* routing
distribution. Its own header says to treat every number it produces as a
prediction to be checked. This is that check: 505 tokens of real routing
captured from Qwen3-30B-A3B on the A100, in the `ZTRC` format the
simulator already read.

## The model was wrong about skew, and it mattered

| | synthetic assumption | **measured** |
|---|---|---|
| top-25% of experts take | 60% | **93.2% / 86.4%** |
| activations reusing the previous token's expert | 30% | **36.9% / 47.4%** |

Two different prompts. Routing is **far more skewed** than assumed --
a quarter of the experts take nearly all the traffic.

## Which changes the policy answer

At 32 slots of 128 (3.62 GB resident, **21% of the model**):

| policy | prompt A | prompt B |
|---|---|---|
| LRU | 88.6% | 82.6% |
| **LFU** | **93.9%** | **87.6%** |
| pinned(16)+LRU | 80.1% | 78.6% |
| Belady (bound) | 95.5% | 91.8% |

**LFU beats LRU by 5.3 and 5.0 points, and lands within 1.6 of optimal.**
That is the direct consequence of the skew being real: when a quarter of
the experts take 93% of activations, frequency predicts the future better
than recency does. Pinning the top-N is *worse* than plain LRU at this
size -- it spends slots on a static guess that LFU discovers dynamically.

The gap is widest where it matters most. At 8 slots LFU scores 46.4%
against LRU's 25.5% -- **1.8x** -- and at 16 slots 71.6% against 53.1%.
Small budgets are exactly the case the streaming path exists for.

## What it predicts for throughput

Using the measured 26.70 GB/s and 1.02 GB of experts per token:

```
token ms = 7.1 + (1 - H) * 38
```

| | hit rate | predicted |
|---|---|---|
| 32 slots, LRU | 88.6% | 87.5 tok/s |
| **32 slots, LFU** | **93.9%** | **106.2 tok/s** |
| 32 slots, LFU (prompt B) | 87.6% | 84.7 tok/s |

So roughly **85-106 tok/s while holding 21% of the model**, against
140.6 fully resident. A prediction, not a measurement: it assumes every
miss costs a full transfer with no overlap credit, which the prefetch
window should improve, and it ignores per-transfer latency, which will
hurt. Both effects are real and they push in opposite directions.

## Capture is opt-in

`ZERU_TRACE_ROUTING=<path>` records the routing decisions. The download
forces a sync, so it costs throughput (119 tok/s while tracing against
140.6 without) and is off by default.

---

# LFU and LRU cross over, and the crossing is the useful finding (2026-12-07)

Yesterday's simulator said LFU beat LRU everywhere. Run through the
**shipping `CacheSet`** rather than the simulator's own models, against
real traces, the picture is sharper and partly different.

## Qwen3-30B, two prompts

| slots | LRU | LFU | gain | evict/token |
|---|---|---|---|---|
| 8 | 25.5% | **45.2%** | **+19.7** | 209.7 |
| 16 | 53.1% | **69.5%** | **+16.4** | 115.8 |
| 24 | 69.9% | **82.4%** | **+12.6** | 65.1 |
| 32 | 88.6% | **91.2%** | +2.6 | 30.8 |
| 48 | **97.9%** | 97.1% | −0.8 | 6.5 |
| 64 | **98.3%** | 98.1% | −0.1 | 1.1 |

Second prompt: +10.1 at 8 slots, +1.7 at 32, **−1.2 at 48**.

## There is a crossover, and it sits where capacity stops being scarce

LFU wins by **20 points** at 8 slots and **loses slightly** at 48. Both
prompts agree on the shape and on roughly where it turns.

The mechanism is visible in the eviction column. At 8 slots a token
causes **209.7 evictions**; at 48 it causes 6.5. When nearly every
admission costs an eviction, picking the right victim is the whole game
and frequency picks better. Once the working set fits, almost nothing is
evicted, both policies hold the same experts, and LFU's refusal to
forget becomes a small liability.

So the earlier claim that "LFU wins" was too simple. **LFU wins where it
matters** -- small budgets, which is the entire reason to stream -- and
is a wash or marginally worse where you had enough memory anyway.

The policy is therefore selectable (`ZERU_CACHE_POLICY`), defaulting to
LFU, rather than hardcoded. The old module header asserted LRU on the
strength of one OLMoE measurement; re-measured, LFU wins on OLMoE too,
by 4-10 points across every budget below 48.

## Why the simulator and the implementation disagreed

The simulator reported LFU at 93.9% against LRU's 88.6% at 32 slots;
the real cache says 91.2% against 88.6%. The simulator models the
policies separately from the code that ships. These numbers come from
the `CacheSet` the runtime will actually call, which is the only version
whose behaviour is a fact rather than a prediction.

`hitrate` exists because `replay` must build a backing file the size of
the model -- 36 GB for Qwen3, which does not fit beside the 17 GB
artifact. Policy decisions need no bytes, so this measures them alone.

## Transfer cost, corrected

A Qwen3 token reads **0.91 GB** of experts, not the 1.02 GB estimated
earlier (the earlier figure double-counted scales). At the measured
26.70 GB/s a full miss costs **34 ms**, so:

| | hit rate | predicted |
|---|---|---|
| 32 slots, LFU, 3.62 GB resident | 91.2% | 139 tok/s |
| 24 slots, LFU, 2.72 GB resident | 82.4% | 84 tok/s |
| 16 slots, LFU, 1.81 GB resident | 69.5% | 57 tok/s |

Still a prediction: it assumes a miss costs a full serial transfer and
gives no credit for the prefetch window, and it ignores per-transfer
latency. The point of wiring the cache is to replace these with measured
numbers.

---

# Per-transfer cost, and why experts must be gathered (2026-12-07)

Before wiring the copy path, two facts about the artifact that decide
its shape.

## One expert is nine disjoint regions, not one

An `ExpertStack` tensor holds all 128 experts of one projection for one
layer, but weights, scales and biases are each their own contiguous
region. Arithmetic reproduces `inspect` exactly:

| per expert, one projection | |
|---|---|
| weights | 0.786 MB |
| scales | 0.049 MB |
| biases | 0.049 MB |
| **total** | **0.885 MB** |

x128 experts gives 100.7 / 6.3 / 6.3 MB, which is what `inspect`
reports. So fetching one expert means **3 projections x 3 parts = 9
slices**, at three different strides.

## Submission costs 1.87 us per copy

Measured on the A100, issuing copies of decreasing size until only the
fixed cost remains:

| transfer | bytes | us | GB/s |
|---|---|---|---|
| scales/biases slice | 49 KB | 3.79 | 12.96 |
| one projection's weights | 786 KB | 31.35 | 25.08 |
| one expert, gathered | 885 KB | 35.12 | **25.20** |
| nine experts, gathered | 8 MB | 302.61 | **26.44** |
| **fixed cost** | 16 B | **1.87** | — |

Small transfers do not reach PCIe speed: a 49 KB slice runs at 12.96
GB/s against 26.44 for an 8 MB one. Half the time on a scales slice is
submission.

## Which decides the design

At the measured miss rates, issuing nine copies per expert against
gathering them into one:

| slots | miss/token | 9 copies each | gathered |
|---|---|---|---|
| 8 | 209.7 | **3.52 ms** | 0.39 ms |
| 16 | 115.8 | 1.94 ms | 0.22 ms |
| 24 | 65.1 | 1.09 ms | 0.12 ms |
| 32 | 30.8 | 0.52 ms | 0.06 ms |

A token takes 7.1 ms resident. At 8 slots the naive form spends **3.52
ms of pure submission** -- half the budget, before a byte moves. Gathered
it is 0.39 ms.

So the host stages an expert's nine slices into one pinned block and
issues a single DMA. That also buys the bandwidth difference: 25.20 GB/s
for a gathered expert against 12.96 for its scales alone.

**This is why `expert_index` exists in the format** -- a per-expert
page-aligned range so a fetch is one read. It is currently written as
`{offset: 0, len: 0}`: the compiler never populated it, because nothing
streamed on CUDA. Slicing works without it, since an ExpertStack has
uniform stride and expert *e* is addressable arithmetically, but the
gather has to be done by the host either way.

---

# Expert streaming runs, and the bottleneck is the host (2026-12-07)

Qwen3-30B generates **identical tokens at every memory budget**, down to
8 of 128 experts resident -- 1.02 GB of a 17.17 GB model.

```
reference:  549,220,16,198,422,8093,25,1698,549,220,16,198,422
 64 slots:  549,220,16,198,422,8093,25,1698,549,220,16,198,422
 32 slots:  549,220,16,198,422,8093,25,1698,549,220,16,198,422
  8 slots:  549,220,16,198,422,8093,25,1698,549,220,16,198,422
```

## The curve

| slots | pool | of 17.17 GB | tok/s | predicted | ratio |
|---|---|---|---|---|---|
| full | 17.17 GB | 100% | **132.5** | — | — |
| 64 | 8.15 GB | 47% | 91.4 | 130.2 | 0.70x |
| 48 | 6.12 GB | 36% | 79.8 | 123.7 | 0.65x |
| 32 | 4.08 GB | 24% | 50.1 | 99.1 | 0.51x |
| 24 | 3.06 GB | 18% | 34.2 | 76.4 | 0.45x |
| 16 | 2.04 GB | 12% | 23.1 | 57.2 | 0.40x |
| 8 | 1.02 GB | 6% | 13.3 | 38.9 | 0.34x |

**The prediction was wrong, and in an instructive way.** `7.1 + (1-H) x 34`
assumed the transfer was the cost. It is not:

| 32 slots | |
|---|---|
| hit rate | 81.9% |
| host wait for DMA | **0.05 ms/token** |
| host gather | **8.13 ms/token** |
| copies issued | 650/token |

The DMA is **fully hidden** -- 0.05 ms of waiting against 7.1 ms of
compute, exactly as `test_overlap` promised. What costs is `gather`: a
single-threaded `memcpy` assembling nine slices per expert out of the
mapping. At 8 slots it is 36.17 ms/token against a 7.1 ms compute
budget, and throughput tracks it almost exactly.

So the honest statement is that **streaming works and PCIe is not the
limit** -- the limit is one CPU thread copying 19 to 75 GB per token's
worth of slices. That is a solvable problem (`zeru-cache` already has a
threaded read pool for exactly this), and it is a different problem from
the one predicted.

## Three bugs found getting here

**Event reuse.** Two completion events shared across 48 layers:
`cuEventRecord` on an already-recorded event moves it, so layer 2's
recording resolved the wait layer 0 had queued. Failed at exactly layer
2, the first reuse. One event per layer.

**Expert-major pool.** The first layout gathered gate/up/down into one
contiguous slot. It cannot work: the kernel derives both the weight and
the scale address from a single `e_rows`, but a weight row is 1024 bytes
and a scale row is 64, so no stride advances both by one expert. The
pool is projection-major, matching the artifact, and the hot kernel is
untouched.

**A slot handed to two experts.** The one that mattered. A full LFU set
evicts the lowest-count resident expert -- but an expert admitted a
moment ago in the same batch also has count 1, so the set evicted an
expert it had just loaded and reused its slot. The second transfer
overwrote the first. Output stayed correct for three tokens and then
drifted, which is why it took a byte-level verifier to find: the pool
held expert 40 where expert 86 was expected.

Slots are now pinned for the duration of a batch and released after, and
`Lookup::Full` makes an over-subscribed set an error rather than silent
corruption. The same discipline is mirrored in `hitrate`, so the
measured policy is the one that runs.

`ZERU_STREAM_VERIFY=1` keeps the byte-level check available: it compares
every fetched expert against the artifact and names which expert a slot
actually holds.

---

# Threading the gather, and where it does and does not help (2026-12-07)

The gather was the measured bottleneck: 8.13 ms/token at 32 slots
against 0.05 ms of waiting for DMA. One thread memcpys 2.65 MB chunks at
**2.32 GB/s** on this host, and the box has 48 cores.

## The first attempt made it worse

A pool of 16 threads, one expert per job:

| | serial | 16 threads |
|---|---|---|
| 32 slots | 8.13 ms | **8.92 ms** |
| 8 slots | 36.17 ms | 23.90 ms |

Better where there is work, **worse where there is not**. The reason is
in the miss rates:

| slots | miss/token | jobs per layer |
|---|---|---|
| 8 | 209.7 | 4.37 |
| 16 | 115.8 | 2.41 |
| 32 | 30.8 | **0.64** |
| 64 | 1.1 | 0.02 |

A batch is one layer's misses. At 32 slots that is **0.64 experts**, so
the pool was being woken, notified and joined to copy less than one
block. The hand-off cost more than the copy saved.

## Copy inline below three jobs

| slots | serial | pool always | **final** |
|---|---|---|---|
| 64 | 2.6 ms | 1.72 | **1.72** |
| 32 | 8.13 ms | 8.92 | **6.58** |
| 16 | 20.1 ms | 17.94 | **15.75** |
| 8 | 36.17 ms | 23.90 | **22.20** |

Threads are also capped at `n_active`, since a batch can never exceed
one layer's active experts.

## The curve

| slots | pool | of 17.17 GB | before | **after** |
|---|---|---|---|---|
| full | 17.17 GB | 100% | 132.5 | **132.3** |
| 64 | 8.15 GB | 47% | 91.4 | 90.5 |
| 48 | 6.12 GB | 36% | 79.8 | 78.3 |
| 32 | 4.08 GB | 24% | 50.1 | **47.8** |
| 24 | 3.06 GB | 18% | 34.2 | 32.8 |
| 16 | 2.04 GB | 12% | 23.1 | 23.7 |
| 8 | 1.02 GB | 6% | 13.3 | **15.9** |

Honest reading: **a 19% gain at 8 slots, roughly flat elsewhere, and
slightly down in the middle.** Gather time fell at every size, but
throughput did not follow, which means something else now shares the
critical path at moderate budgets -- most likely the per-layer
`sel.download` sync that demand paging requires. That is the next thing
to measure, not to guess at.

Output stays byte-identical to the resident model at every budget, and
the byte-level verifier is clean at 8 slots.

## What this says about the design

Parallelism helps in proportion to the work available, and at useful
cache sizes there is very little per layer -- which is itself the point:
a good cache leaves nothing to copy. The streaming path is now limited
by *latency*, not bandwidth, and latency is attacked by prefetching
during the router's window rather than by more threads.

---

# The streaming cost is a host round trip, not bandwidth (2026-12-07)

I recommended prefetch as the next step. **Measuring first showed it
cannot work**, and found the real cost.

## Where a streamed token actually goes

At 32 slots, per token:

| | ms |
|---|---|
| `sel` download (host sync) | **13.07** |
| gather | 8.00 |
| host wait for DMA | 0.05 |
| **total token** | **21.4** |

13.07 + 8.00 = 21.1, which is the whole token. The GPU's 7.6 ms of work
is entirely hidden inside the sync. **The host is the critical path.**

13.07 ms over 48 layers is **272 us per layer** -- far too long for a
32-byte copy. It is not the transfer, it is the sync: reading `sel`
waits for every kernel queued before it.

## Why prefetch cannot help

```
attention(L) -> norm -> router(L) -> SELECTION -> experts(L)
```

The host must see SELECTION to know which bytes to copy, and the GPU
cannot produce it until attention(L) finishes. Layer L+1's routing
depends on layer L's output, so there is nothing to prefetch. The
dependency is real and no amount of stream engineering removes it.

## Confirmed by making misses impossible

With all 128 experts resident -- a cache that can never miss:

| | |
|---|---|
| hit rate | 93.6% |
| `sel` download | **8.80 ms/token** |
| throughput | **81.4 tok/s** against 132.3 resident |

**The round trip costs 38% with zero streaming benefit.** That is the
whole gap, and it is independent of the cache.

## An attempted fix, and why it failed

Moving the readback to its own stream with `cuMemcpyDtoHAsync` looked
like a 3x win -- 134.4 tok/s at 32 slots -- until the hit rate read
**99.9% at 8 slots**, which is impossible. The copy stream was reading
`sel` before the router wrote it, so every layer saw the previous
layer's selection.

Ordering it correctly restored both the right answer and the original
13 ms. The async readback is kept because it is the right mechanism, but
it does not avoid the dependency.

A number too good to be true was the only signal; the tokens were still
plausible. Hit rate turned out to be the cheapest correctness check
available on this path.

## What would actually fix it

Keep the cache decision **on the device**. A kernel can map expert to
slot if the slot table lives in VRAM, so a hit -- 83% of accesses at 32
slots, 100% once warm -- never crosses to the host. Only misses would,
and they are the minority the streaming design is built around.

That is a different piece of work from prefetching, and it is the one
the measurement points at.

---

# Device-side slot mapping: correct, but the sync was never the payload (2026-12-07)

The measurement said a hit should not cross to the host, so the cache's
expert-to-slot table now lives in VRAM and a kernel resolves it. The
host reads back a 4-byte miss counter instead of 32 bytes of selection.

| slots | before | after |
|---|---|---|
| 128 (never misses) | 81.4 | **86.5** |
| 64 | 90.5 | 83.0 |
| 32 | 47.8 | 42.0 |
| 8 | 15.9 | **16.4** |

**Marginal at best, worse in the middle.** The `sel` download still costs
8.19 ms/token at 128 slots against 8.80 before.

## Why: the cost is the sync, not the bytes

`miss_count` does the same thing the old `download` did -- order against
every queued kernel, then block the host:

```
compute_drained.record_null()   <- orders against ALL queued work
compute_drained.wait(copy)
copy_dtoh_async(4 bytes)
sel_ready.sync()                <- blocks the host
```

Moving 4 bytes instead of 32 changes nothing, because the payload was
never the cost. The device table removes the need to know *which*
experts missed; the host still has to learn *whether* any did, and that
question costs a full sync per layer, 48 times per token.

So the next thing to try is not a smaller payload but **fewer syncs**:
ask once per token rather than per layer, which means speculating that a
layer hits and correcting when it does not.

## Three bugs, each found by a different instrument

**Hits were not pinned.** `fetch_misses` passes only the missed experts
to `fetch`, so the ones the kernel had already resolved were evictable
-- a miss could take the slot the device table had just recorded. The
same hazard as before, in a new place.

**Pinning every resident expert.** The first fix pinned all 32 residents
and the set correctly reported `cache full with 32 slots and 8 active
experts`. Only the experts this layer selected are live.

**Pinning expert ids as if they were slots.** `sel` as the kernel leaves
it holds slot ids at resolved positions and **expert ids at missed
ones**. Pinning the latter pins an arbitrary slot. Visible only at 8
slots, where the table verifier passed and the output still differed --
the table was right, the pins were not.

`ZERU_VERIFY_TABLE=1` checks the device table against the host cache
every layer and names the first expert they disagree about. It is what
separated "the table is wrong" from "the pins are wrong", which reading
the code had not.

---

# Zero-copy streaming: the sync is gone, the throughput is not (2026-12-07)

The host sync was 8.19 ms of an 11.5 ms streamed token even when nothing
needed fetching. This removes it: the artifact is page-locked, every
expert has a device-readable host address, and a kernel reads an absent
expert **where it already is**. A miss stops being an event.

| | |
|---|---|
| `sel` sync | **8.19 ms -> 0.09 ms** |

That part worked completely. The throughput did not follow:

| slots | pool | before | after |
|---|---|---|---|
| full | 17.17 GB | 135.5 | — |
| 128 | 16.31 GB | 86.5 | 83.4 |
| 64 | 8.15 GB | 83.0 | 81.1 |
| 32 | 4.08 GB | 42.0 | **45.9** |
| 16 | 2.04 GB | 22.1 | 22.6 |
| 8 | 1.02 GB | 16.4 | 15.4 |

**Roughly flat.** Removing 8 ms of sync per token did not buy 8 ms of
throughput, which means the sync was overlapping work that now simply
happens elsewhere -- the admissions still move the same bytes, and a
miss still reads 2.65 MB over PCIe at 26.71 GB/s against 675.63 from
VRAM.

Measured directly: a kernel reading host memory gets **26.71 GB/s**, the
same rate a DMA achieves, against **675.63 GB/s** from VRAM. So
zero-copy costs no bandwidth relative to staging, but a miss is still
25x slower than a hit, and that is what sets the curve.

## What it did prove

The host is now **off the critical path entirely**: 0.09 ms per token
against 8.19. Any future gain comes from raising the hit rate, not from
plumbing. That is a cleaner place to stand than before, even though the
number did not move.

## Four bugs, in order

**Nothing filled the cache.** Removing the fetch removed admission, so
`slot_of` stayed empty and every read went to host -- a flat 21 tok/s at
every budget. That is exactly host-resident speed: 1.02 GB/token at
26.71 GB/s is 38.2 ms, plus 5.9 ms of other work, is 22.7 tok/s. The
arithmetic matching the measurement is what identified it.

**`cuMemHostRegister` refuses a read-only mapping.** Measured: error 1
for `PROT_READ`, 0 for `PROT_READ|PROT_WRITE`. The artifact is now
mapped writable though nothing writes; `MAP_PRIVATE` keeps the file
untouched.

**Admission copied the wrong expert.** `admit_expert` was given
`bases_out`, which holds *this* layer's resolved experts, while the plan
names the *previous* token's. Indexed into the full host base table
instead.

**Region offsets were not scaled by slot count.** The pool is
projection-major, so a region's base is `region_base[r] * slots`.
Uploading the unscaled bases put eight of nine regions in the wrong
place and the model emitted zeros -- while the slot table verified
clean, because the table was right and the contents were not.

**Admission raced the kernels reading those slots.** Correct at 128
slots where nothing is evicted, wrong below. Admissions now run after
the layer's kernels are queued, ordered by two events rather than a host
block.

---

# Profiling the zero-copy path (2026-12-07)

At 128 slots -- every expert resident, zero gather, zero copies, 0.09 ms
of sync -- the zero-copy path runs **85.6 tok/s against 136.1**. Nothing
streaming happens, so the gap is the mechanism itself.

Traced:

| kernel | ms | % | calls |
|---|---|---|---|
| `[CUDA memcpy HtoD]` | 829.87 | **45.9%** | 1211 |
| `admit_expert` | 281.86 | **15.6%** | 2690 |
| `moe_gate_up_zc` | 278.73 | 15.4% | 2160 |
| `moe_down_zc` | 156.58 | 8.7% | 2160 |
| `q4_matvec_off` | 60.89 | 3.4% | 4365 |

Two findings:

**Admission is 15.6%, more than the gate_up kernel it serves.** 2690
calls over 40 tokens is 67 per token, still running at full residency.
It converges -- only the 8 experts per layer in the previous token's
selection are admitted, so filling 128 slots takes many tokens -- but
during that time it costs more than the compute.

**`memcpy HtoD` is 45.9%**, which at 128 slots is the pool being filled.
Same cause.

One fix applied: `moe_down_zc` did one row per block where
`moe_down_off` does two. A down row is half a gate_up row, so a block
with one row has too little sequential work. Restoring the pairing gave
84.3 -> 85.6 tok/s -- real but small, and not the main cost.

## Honest standing on streaming

Five attempts: threading the gather, a device-side slot table,
zero-copy reads, device-side admission, and restoring the row pairing.
Each removed a measured cost. The curve has not moved:

| slots | first measurement | now |
|---|---|---|
| 32 | 50.1 | 46.6 |
| 8 | 13.3 | 15.5 |

What *has* changed is where the cost lives. It began as a host round
trip (8.19 ms/token), then a single-threaded gather (8.13 ms), and is
now admission traffic. Each fix exposed the next layer, which is
progress of a kind -- but after five rounds the honest reading is that
**the design moves the cost around rather than removing it**, and the
remaining gap is structural: a miss reads host memory at 26.71 GB/s
against 675.63 from VRAM, 25x slower, and admission pays that cost
again to populate the cache.

Correctness is not in question: output is byte-identical to the
resident model at every budget, on every model, verified by three
independent instruments.

---

# Weights persist in VRAM across restarts: 968 ms -> 174 ms (2026-12-07)

Zeru's first stated goal was fast cold start. On Metal it opens a 3.89
GB artifact in 2.4 ms. On CUDA it was spending ~950 ms uploading 17.17
GB on every start, because the weights had to cross PCIe each time.

A holder process now keeps them in VRAM and hands out a 64-byte CUDA IPC
handle:

| | ms |
|---|---|
| without holder | 816 / 968 / 968 |
| **with holder** | **180 / 175 / 174** |

**5.6x.** The mechanism is as fast as advertised: mapping 2.15 GB took
**0.23 ms** in isolation, so what remains is parsing and buffer setup,
not weight movement.

Memory is genuinely shared, not duplicated: holder 16796 MiB + client
1024 MiB = 17.8 GB total on the card, against 34 GB if each held a copy.

## It costs 8% of throughput

| | tok/s |
|---|---|
| no holder | 135.1 / 135.2 / 134.9 |
| with holder | 123.4 / 123.3 / 124.9 |

Consistent across interleaved runs, so it is real. It is **not** the
holder competing for the GPU: a non-IPC client measured **136.9 tok/s
with the holder idle and resident**. The cost is in reading through an
IPC mapping itself.

That is a genuine trade, not a bug: 794 ms saved once against ~8% of
every token after. Worth it for a process that restarts often, wrong for
one that runs for hours -- which is why `ZERU_WEIGHTD=1` is opt-in and
absence of a holder silently falls back to uploading.

## Safety

The artifact path is the key, compared after canonicalisation. A client
asking for a model the holder is not serving gets `ERR holding a
different artifact` and uploads instead -- verified by pointing an OLMoE
run at a Qwen3 holder, which fell back and produced identical output.

The store's content-keyed filenames already encode quantization and
format version, so matching paths mean matching bytes.

A mapped buffer must be **closed, not freed**: the memory belongs to the
holder, and `cuMemFree` on it would release another process's
allocation. `DeviceBuffer` carries a flag so `Drop` does the right one.

## Two stale call sites

`test_overlap` and `test_dma_cost` still used the four-argument
`copy_async` from before the source-offset parameter was added. They are
standing regression tests, so they were fixed rather than deleted.

---

# A planner: decide how to run, and say why (2026-12-07)

Sixteen environment knobs currently decide throughput -- `ZERU_SLOTS`,
`ZERU_CACHE_POLICY`, `ZERU_WEIGHTD`, `ZERU_Q4T`, `ZERU_MOET` and the
rest. Today every one of them was chosen by measuring. A user cannot do
that, and getting one wrong is silent: 48 slots where 32 fits wastes 1.5
GB, LRU where LFU belongs costs 20 points of hit rate, and a weight
holder on a long run pays 8% of every token to save 794 ms once.

`plan` probes the machine, reads the artifact's own `MemoryPlan`, and
prints what it would do and why:

```
machine:
  NVIDIA A100 80GB PCIe x2
  VRAM 66.4 GB free of 85.1
  host RAM 465 GB, 48 cores
  disk 23 GB free

plan:
  model is 17.17 GB of weights, 128 experts
  fits whole with 47.1 GB to spare
  weight holder off: one long run, so 8% per token exceeds 794 ms once
  2 GPUs present: one replica each gives ~2x aggregate
```

`ZERU_PRETEND_VRAM` plans for a smaller card than the one present,
because the streaming half of the logic only runs when memory is tight
and this machine has 66 GB free:

| pretend | decision |
|---|---|
| 24 GB | resident, 4.7 GB spare |
| 16 GB | 64 slots, **LRU** |
| 8 GB | 32 slots, **LFU** |
| 6 GB | 16 slots, LFU |
| 4 GB | **refused** |

The policy flips at the measured crossover: LFU where nearly every
admission evicts, LRU where the working set nearly fits.

**Every recommendation was then run, and every one produced output
byte-identical to the resident model.** A planner that suggested a
configuration that did not work would be worse than no planner.

## Each decision cites the measurement behind it

| decision | basis |
|---|---|
| slots | free VRAM minus non-expert weights and working space |
| policy | LFU +20 points at 8 slots, -0.8 at 48 |
| gather threads | a batch is one layer's misses, at most `n_active` |
| holder | 794 ms saved once against 8% per token |
| replicas | 99.4% scaling measured across two A100s |

## It refuses rather than guesses

```
REFUSED: 0.99 GB left for experts after 0.87 GB of non-expert weights
and 2.1 GB of working space, which holds 7 per layer; 8 are active,
and a layer that cannot hold its own experts would evict them mid-use
```

The first version of that message compared the pool against *total*
free VRAM and read as an arithmetic error -- "needs 1.0 GB and 4.0 GB is
free". The decision was right and the explanation was not, which in a
tool whose whole purpose is explanation is the same as being wrong.

9 tests cover the thresholds, including that a dense model is refused
rather than streamed, that slots never fall below `n_active`, and that
the refusal names the shortfall.

## The planner reads live headroom, including a running holder

Two facts it now reads from the machine rather than from flags:

**Free VRAM, not total.** With a holder occupying 17.17 GB the plan
reports 48.8 GB free of 85.1 and sizes against the smaller number. A
second engine on a busy card gets a different plan than the first on an
idle one, which is the whole point of planning at run time.

**A holder that is already serving.** Before this, a holder could be
live and answering -- 182 ms cold start available -- while the plan
still said "weight holder off", because it reasoned from a `--restarts`
flag instead of from what was running. It now probes the socket:

| state | decision |
|---|---|
| holder serving this artifact | **ON** -- resident either way, 174 ms instead of 968 |
| no holder, `--restarts` | ON -- start `weightd` alongside |
| no holder, single run | off -- 8% per token exceeds 794 ms once |

The middle case is advice; the first is an observation. Distinguishing
them matters because the arithmetic differs: when the weights are
already in VRAM there is no 794 ms to save or spend, only the 8% to
decide about, and for a short run that trade is worth taking.

## Disk headroom: prune by space, not by count

The store's `--prune` took `--keep N`, which asks the user to convert
gigabytes into a count by hand. The question a full disk actually poses
is "make room for this compile", so `--free GB` answers that directly:
oldest unpinned first, stopping as soon as enough is reclaimed.

| asked | selected |
|---|---|
| 0.5 GB | one artifact, 0.71 GB |
| 1 GB | two, 4.61 GB (0.71 alone is not enough) |
| 50 GB | all 4.61 GB, with a warning that it is short |

The first version used `take_while`, which kept everything up to *and
including* the item that crossed the threshold and then carried on --
asking for 1 GB selected 4.61.

The space preflight now names the fix instead of only the problem:

```
refusing to compile: need 18.2 GB (17.2 artifact + 1.1 scratch),
9.7 GB free on /home/zyora/zeru-models
  `zeruc --prune --free 4.6` would reclaim 4.6 GB of unpinned artifacts
```

That number was `.ceil()`ed at first, so the advice said `--free 5` when
only 4.6 GB existed and following it printed a warning. A suggestion
that does not work as printed is worse than none.

---

# Attention biases: Qwen2.5 runs (2026-12-07)

```
prompt:  "Hello, how are you"
output:  " today? I'm just fine, thank you for your understanding."
```

**414.5 tok/s** on Qwen2.5-0.5B. The same model compiled two days ago,
ran at 429 tok/s, and emitted noise, because `q_proj.bias` -- a
different tensor from the `q_proj.biases` every quantised matrix carries
-- was silently dropped. Nothing was NaN at any layer; only decoding the
tokens revealed it.

## Where the bias goes

`AttnQkv` already uses all three of its tensor slots for n1/q/k, so the
three bias vectors ride on their own `Prefetch`, marked `imm=2`. That op
is now a general carrier: `imm=0` holds the q/k norms, `imm=1` the dense
FFN's `down`, `imm=2` the attention biases.

The matvec applies it in the epilogue, in float before the cast so the
value is not rounded twice:

```c
if (p.has_bias) {
    t += __half2float(
        reinterpret_cast<const __half*>(weights + p.bias)[row]);
}
```

`has_bias` is a flag rather than a sentinel offset, because 0 is a legal
offset into the weights buffer.

Detection is probed, not configured: `attention_bias` in config.json is
advisory and Qwen2.5 ships it as `null` while carrying the tensors.

## No cost to models without it

| | before | after |
|---|---|---|
| Qwen3-30B | 134.3 | **137.0** |
| OLMoE | 375.8 | **379.3** |
| TinyLlama | 354.4 | **363.0** |

Identical tokens. The branch is one predicted test per row, and these
measurements are within run-to-run noise of each other.

## Refusals now six, not seven

| still refused | found in |
|---|---|
| sandwich norms | Gemma 2, Gemma 3 |
| enabled sliding window | Gemma 2, Gemma 3 |
| logit softcapping | Gemma 2 |
| `query_pre_attn_scalar` != head_dim | Gemma-2-27B, Gemma-3-27B |
| llama3 rope scaling | Llama-3.2-1B |
| unquantised non-embedding tensors | mixed-precision MLX |

42 tests pass.

---

# The compiler stops refusing Gemma; the backend states its own limits (2026-12-07)

Four Gemma 2/3 facts were refusals in the compiler. They are now
detected and recorded, because an artifact should describe the model
faithfully and each backend should say what it cannot execute.

| fact | recorded as |
|---|---|
| sandwich norms | `SANDWICH_NORMS` flag + two extra norms per layer |
| sliding window | `window` and `sliding_period` in the shape |
| logit softcapping | `attn_softcap`, `final_softcap` |
| `query_pre_attn_scalar` | `attn_scalar`, used by the runtime's softmax |

The last one was already a silent correctness risk: the attention scale
was `1/sqrt(head_dim)`, which is right for every model measured but
wrong for gemma-2-27b (144) and gemma-3-27b (168). It now comes from the
artifact.

Sliding periods are detected rather than assumed: Gemma 2 alternates
1:1 from layer 0, Gemma 3 runs five sliding layers then one full.
Qwen2.5 declares `sliding_window: 32768` with `use_sliding_window:
false` and is correctly read as unwindowed.

## The refusal moved, it did not disappear

The CUDA backend refuses at load time with the reason:

```
this artifact needs sandwich norms (Gemma 2/3), which the CUDA backend
does not implement yet. The compiler records it faithfully; the kernels
are what is missing.
```

That is the honest split: the compiler understands these models, the
kernels do not run them. Putting the check in the backend means Metal
can state different limits, and an artifact stays a true description
rather than a record of one backend's gaps.

## A stale-binary trap

After adding fields to `ModelShape`, every model failed with `tensor 0
ends at 3406213205835189567`. The header had not overflowed -- it is 240
bytes of 256. The compiler binary was an hour old: copying sources onto
the box does not update mtimes cargo trusts, so artifacts were still
being written with the old layout while the runtime read the new one.

Worth remembering: a format change needs `touch` on the sources, and the
symptom is a wild offset rather than a version mismatch.

## No regression

| | tok/s |
|---|---|
| Qwen3-30B | 140.2 |
| OLMoE | 384.1 |
| Qwen2.5-0.5B | 415.8 |
| TinyLlama | 371.8 |

Identical tokens, and streaming still byte-identical at 32 and 8 slots.
43 tests pass.

---

# Sliding window, softcapping and sandwich norms in the kernels (2026-12-08)

Three of the four Gemma 2/3 gaps are now implemented rather than
refused. The compiler already recorded them; these are the kernels.

**Sliding window** turned out to be a bound, not a new kernel. The
attention loop already distributed chunks over `[0, len)` with `len`
read from a device pointer; a windowed layer distributes over
`[len - window, len)` instead. Both the warp and the fallback variant
changed by four lines each.

Which layers are windowed comes from the period: the last layer of each
period sees full context, so a layer is windowed unless
`(i + 1) % period == 0`. Gemma 2's period of 2 alternates from layer 0;
Gemma 3's period of 6 gives full attention at layers 5, 11, 17.

**Attention softcapping** is `x/c -> tanh -> x*c` applied after the
scale and before the softmax, at each kernel's single scaling site. A
zero cap skips it, which is every model but Gemma 2.

**Sandwich norms** needed one new kernel. Everywhere else does
`residual += out; next = norm(residual)`, which `accum_rmsnorm` fuses.
Gemma 2/3 does `residual += norm(out)` -- the norm runs over the
sublayer output, not the sum, and the residual is left unnormalised for
the next sublayer. The same `post_attention_layernorm` tensor drives
both, which is why the artifact carries a flag: the names cannot tell
them apart.

The two cannot be fused, so a Gemma layer runs one more launch than a
Llama layer. That cost is only paid by models that need it.

## What is still refused

Only the final-logit cap, which belongs after `lm_head` where the
sampler reads logits directly:

```
this artifact needs final-logit softcapping (Gemma 2), which the CUDA
backend does not implement yet.
```

## No regression

| | tok/s |
|---|---|
| Qwen3-30B | 138.5 |
| OLMoE | 387.8 |
| Qwen2.5-0.5B | 419.9 |
| TinyLlama | 371.7 |

Identical tokens on all four. 45 tests pass, including the window
pattern checked against the reference layout without needing a Gemma
checkpoint on the box.

**Untested against a real model.** No Gemma 2 or 3 checkpoint is
available here, and 22 GB of disk will not hold one beside Qwen3. The
arithmetic is verified; the model is not. That distinction is worth
keeping until a checkpoint confirms it.

---

# Gemma 2 on the box: compiles and runs, output still wrong (2026-12-08)

Qwen3 did not have to be deleted. **gemma-2-2b-it-4bit is 1.4 GB**, so
it fits beside everything else with 19 GB to spare, and it exercises
every Gemma feature: sliding window 4096, attention cap 50.0, final cap
30.0, sandwich norms, tied embeddings, GeLU.

It compiles cleanly -- 26 layers, 184 ops, 78 Prefetch carriers (three
per layer) -- and runs at 218 tok/s. The output is one token repeated,
which is the last prompt token, so the model is echoing its input.

## Four things fixed along the way

Each was recorded by the compiler and never applied by the runtime:

* **`SCALE_EMBEDDINGS` was dead.** Gemma multiplies the embedding by
  `sqrt(d_model)`, rounded to bf16 first because the reference computes
  the scalar in f32 and casts it to the weight dtype. For d_model 2304
  that is exactly 48.0; for 3072 it is 55.5 rather than 55.4256.
* **`NORM_OFFSET_ONE` reached only the sandwich path.** Gemma's RMSNorm
  multiplies by `(1 + w)` everywhere -- norm1, the final norm, the
  feedforward norms. Its weights are centred on zero, so reading them
  the Llama way scales activations by roughly nothing.
* **`post_feedforward_layernorm` was bound and never launched.** The
  FFN output went into the residual unnormed, which is half a sandwich.
* **Final-logit softcapping** is implemented. It is strictly monotone,
  so greedy decoding is unaffected -- verified across the real cap of
  30.0 -- but a sampler added later would otherwise read the wrong
  distribution.

## What the magnitudes say

The tracer counted non-finite values, which says nothing when everything
is finite and wrong. Printing RMS instead:

| | L0 | L1 | L2 |
|---|---|---|---|
| Gemma 2, `x` | 1.7995 | 1.7891 | 1.7528 |
| TinyLlama, `x` | 0.0097 | 0.0115 | 0.0155 |

A working residual **grows** as layers add to it. Gemma's is flat and
roughly 185x larger, so the sublayers are contributing almost nothing
relative to it. That points at the residual being too large rather than
the sublayers being broken, and `sqrt(2304) = 48` is suspiciously close
to a factor applied where it should not be.

Not resolved. Recorded here so the next session starts from the
measurement rather than from the symptom.

## No regression

All four working models emit identical tokens: Qwen3, Qwen2.5, OLMoE
and TinyLlama. 45 tests pass. 19 GB free.

---

# Gemma 2 generates English (2026-12-08)

```
prompt:  "In a"
output:  " global context, it is a common, it is"
```

**200.7 tok/s** on gemma-2-2b-it-4bit. Five model families now run:
Gemma 2, Qwen3-30B MoE, Qwen2.5, OLMoE and TinyLlama.

## The bug was a flag that was never written

The compiler detected sandwich norms correctly -- a debug print
confirmed `model_type="gemma2" gemma_like=true pre_ffn_present=true
sandwich=true` -- but `emit.rs` never wrote `SANDWICH_NORMS` or
`ATTN_BIAS` into the header. `cargo fmt` had reflowed the flag
expression across several lines, so an earlier edit that appended the
two flags silently matched nothing.

The artifact read `flags = 0x0f`: the four original flags set, the two
new ones absent. The runtime therefore took the Llama path through a
Gemma model, and every layer normed the wrong quantity.

## What found it

Not reading the code -- that had been consistent with working for an
hour. Comparing measured magnitudes against arithmetic:

| | measured | if `(1+w)` | if plain `w` |
|---|---|---|---|
| `xn` RMS after norm1 | **0.5065** | 1.2893 | **0.4923** |

0.5065 against 0.4923 says the norm applied plain `w`, so
`norm_offset_one` was false at run time, so the flags were wrong. From
there the header read directly, and `SANDWICH=False` with
`pre_ffn_present=true` localised it to the write rather than the probe.

The RMS tracer earned its place: the old one counted non-finite values,
which is silent when everything is finite and wrong.

## Four dead paths fixed on the way

Each was recorded by the compiler and never applied by the runtime:
`SCALE_EMBEDDINGS` (sqrt(d_model), bf16-rounded), `NORM_OFFSET_ONE`
outside the sandwich path, `post_feedforward_layernorm` bound but never
launched, and final-logit softcapping.

## Five models, no regressions

| | tok/s |
|---|---|
| Qwen2.5-0.5B | 426.3 |
| OLMoE-1B-7B | 388.3 |
| TinyLlama-1.1B | 371.9 |
| **Gemma-2-2b** | **200.7** |
| Qwen3-30B-A3B | 140.1 |

Identical tokens on the four that already worked. Gemma costs one extra
launch per layer, since its norms cannot fuse with the residual add.
45 tests pass, 19 GB free -- Qwen3 never had to be deleted.

---

# Continuous batching, part one: the scheduler (2026-12-08)

## Why batching, measured rather than assumed

Decode at batch 1 runs at **14% of the A100's 1607 GB/s roofline**. A
Qwen3 token reads 1.65 GB of weights -- 1.019 GB of active experts plus
attention and embeddings -- which is 1.03 ms at the roofline against
7.14 ms measured.

Profiling says where the rest goes. Excluding the one-time weight
upload:

| kernel | ms | % | calls | us/call |
|---|---|---|---|---|
| `q4_matvec_off` | 60.40 | 17.7% | 4365 | 13.84 |
| `q4_matvec_off_h` | 57.75 | 16.9% | 6480 | 8.91 |
| `moe_gate_up_off` | 51.72 | 15.1% | 2160 | 23.94 |
| `moe_down_off` | 44.11 | 12.9% | 2160 | 20.42 |
| `accum_rmsnorm` | 19.80 | 5.8% | 2160 | 9.17 |
| | **341.87** | | | **8.55 ms/token** |

**812 launches per token**, most of them 4-24 us. That is launch
overhead and small-kernel inefficiency, not bandwidth.

Batching does not reduce the launch count -- the same kernels run with
more rows each -- it amortises it over B tokens. Projected: **~3-5x
aggregate throughput** at B=8 to 16.

## What the scheduler owns

The KV cache was already paged with a block table, which is what makes
this tractable: sequences need not be contiguous, so one can finish and
be replaced without moving anyone else's pages. That is what makes the
batching *continuous* rather than static.

`Batch` owns the page pool, per-sequence block tables, and admission and
retirement. Four decisions worth stating:

* **Running out of pages retires a sequence** rather than letting it
  write past its last page. A refused answer beats a wrong one, and the
  caller can resubmit.
* **A finished sequence frees its slot and pages immediately**, so the
  next step can admit a replacement. Waiting for the batch's slowest
  member is what makes static batching waste a GPU.
* **Unused block-table entries repeat the last valid page.** The
  attention kernel bounds reads by sequence length, so they are never
  used -- but a repeated valid page cannot fault if that bound is ever
  wrong.
* **Admission returns None rather than erroring** when the batch is full
  or pages are short. That is back-pressure, which a server needs.

20 tests, including that pages are never issued twice and that free plus
held equals the pool across 200 steps of random admission and churn.

One test asserted an absolute page count and failed: the surviving
sequence legitimately grew onto a new page during the same step, so the
free count moved for two reasons at once. The code was right and the
test's arithmetic was not; it now asserts the property.

The kernels still take one sequence. That is part two.

## Part two: measuring the premise first, and finding it wrong

Before writing nine more batched kernels, one measurement: does batching
the matvec amortise anything? Qwen3's shape, 4096 rows x 2048 columns,
B separate launches against one batched launch.

| batch | B x single | batched | speedup | us/seq |
|---|---|---|---|---|
| 1 | 11.86 us | 12.26 us | 0.97x | 12.26 |
| 2 | 23.73 | 21.02 | 1.13x | 10.51 |
| 4 | 47.42 | 38.51 | 1.23x | 9.63 |
| 8 | 94.83 | 73.43 | 1.29x | 9.18 |
| 16 | 190.48 | 143.31 | 1.33x | 8.96 |
| 32 | 381.01 | 282.77 | **1.35x** | 8.84 |

**1.35x at batch 32, not the 3-5x projected.** Per-sequence cost falls
from 12.26 us to 8.84 and then flattens.

## Why the projection was wrong

It assumed 812 launches x ~2.5 us of overhead serialised with the work.
They do not: the GPU overlaps launch with execution, so the launch count
costs far less than the arithmetic suggested.

Checking each hot kernel against the 1607 GB/s roofline:

| kernel | us/call | MB/call | GB/s | % roofline |
|---|---|---|---|---|
| `q4_matvec_off` | 13.84 | 4.72 | 341 | 21% |
| `q4_matvec_off_h` | 8.91 | 4.72 | 530 | 33% |
| `moe_gate_up_off` | 23.94 | 14.15 | 591 | 37% |
| `moe_down_off` | 20.42 | 7.08 | 347 | 22% |

These are bandwidth numbers, not launch-overhead numbers. **Decode is
bandwidth-bound.** The 14%-of-roofline figure for the whole token was
measuring the token's *weight footprint* against wall time, which mixes
the serial dependency chain into a bandwidth ratio and overstates the
headroom.

The 1.35x that is available comes from better occupancy -- one launch
filling the SMs that B small launches leave partly idle -- not from
amortising launches.

## What this changes

Continuous batching is still worth building for a server: it is how one
GPU serves many users at bounded latency, and 1.35x of aggregate
throughput on top of that is real. But it is **not** the 3-5x lever
that would have justified rewriting ten kernels first, and it is **not**
the answer to the PCIe streaming limit either -- a streamed miss is
bandwidth, and batching does not create bandwidth.

The scheduler from part one stands: it is correct, tested, and what a
server needs regardless. `q4_matvec_batch_h` stands as the one batched
kernel, with the benchmark that justifies or refutes the rest.

Stopping here is the honest call. Writing nine more kernels for a
measured 1.35x, before anyone has asked this engine to serve concurrent
traffic, would be building on a projection that the first measurement
contradicted.

## Part three: the batched kernels

Twelve kernels now take a batch dimension, built for the property the
measurement actually supports -- concurrency at bounded latency -- not
for the 3-5x that turned out not to exist.

| kernel | grid | what differs per sequence |
|---|---|---|
| `embed_lookup_batch` | (col, seq) | its token |
| `scale_embed_batch` | (col, seq) | — |
| `rmsnorm_batch` | (seq) | its activations |
| `accum_rmsnorm_batch` | (seq) | its residual |
| `q4_matvec_batch_h` | (row, seq) | its activations; the weight row is shared |
| `rope_batch` | (idx, seq) | **its position** |
| `paged_attention_batch` | (head, chunk, seq) | **its block table and length** |
| `attention_merge_batch` | (head, seq) | its partials |
| `moe_gate_up_batch` | (row, slot, seq) | **its experts** |
| `moe_down_batch` | (row, slot, seq) | its experts |
| `moe_reduce_batch` | (row, seq) | its routing weights |
| `router_topk_batch` | (seq) | its logits |
| `argmax_batch` | (seq) | its logits |

The three in bold are where a batch is not simply "more rows". RoPE
rotates each sequence by its own position; attention reads each
sequence's own pages and stops at its own length; the MoE routes each
sequence to its own experts, which is why batching helps an MoE model
less than a dense one -- the weight read is shared only where two
sequences happen to pick the same expert.

## Checked against the kernels they replace

Every batched kernel is a rewrite of one that already produces correct
output on five models, so the cheapest way to trust it is to run both
over the same data:

```
  q4_matvec       2560 values  IDENTICAL
  rmsnorm        10240 values  IDENTICAL
```

Bit-identical, not approximately equal. That check has to pass before
the decode loop changes, because a batching bug there would look like a
model bug.

Two things the writing caught: the batched attention kernels were
placed above the macro that sizes their accumulators and did not
compile, and the batched router allocated 8 KB of shared memory it
never read, which would have cost occupancy for nothing.

All five models still emit identical tokens with the new PTX linked in.

## Part four: the serving loop, and where it stands

`serve` is a separate binary, not a rewrite of `run`. The single-sequence
engine produces correct output on five models, and putting that at risk
for a measured 1.35x would be the wrong trade. `serve` shares the
artifact, bindings and kernels and drives the batched variants.

**It runs.** Four sequences concurrently, mean width 4.00 of 4, 32 steps,
529.7 tok/s aggregate at 132.8 tok/s per user. The scheduler admits,
advances and retires exactly as designed.

**Its output is wrong**, and the check that says so is the point:

```
  first sequence: 2,2,2,2,2,2,2,2
  SEQUENCES DIVERGED -- they share a prompt and decode greedily
```

Every sequence runs the same prompt under greedy decoding, so they must
produce identical tokens. Divergence means sequences are reading each
other's state. That assertion found three bugs:

**The prompt was never prefilled.** `admit` was told the prompt was
already resident, so attention read uninitialised KV pages. Sequences
are now admitted empty and walk their prompt through the same batched
step -- slower than a dedicated prefill, but correct and one code path.

**Positions were off by one.** A sequence at length L writes slot L, not
L-1, and attention must see L+1 because the token written this step is
part of its own context.

**Widening ran in place.** `half_to_float(&logits, &logits)` overwrites
its own input: an f32 write at index i lands on f16 elements 2i and
2i+1. Two buffers now, for the lm_head and the attention projection.

After those, batch 1 still disagrees with `run` on the same prompt:

```
  serve --batch 1: 2,2,2,2,2,2,2,2,2,2,2,2
  run:             3,3,187,3,1552,310,247,806,14,10816,14511,273,247
```

**Batch 1 disagreeing is the useful finding**: it is not a batching bug
at all, it is the batched pipeline itself. That is a much smaller search
space than "something about concurrency", and it is where the next
session should start.

## What is verified

* The twelve batched kernels are bit-identical to the kernels they
  replace, re-checked after every change.
* `run` is untouched: all five models emit the same tokens they did
  before any of this.
* The scheduler is correct in isolation: 20 tests, page conservation
  under 200 steps of random churn.

## What is not

`serve` produces wrong tokens. The engine is wired and the scheduler
drives it, but the per-step arithmetic has at least one more defect.
Keeping it in a separate binary is what makes that acceptable: nothing
that works today depends on it.

---

# Verifying the claims, and a bug found doing it (2026-12-08)

Every claim re-measured rather than restated.

| claim | verdict |
|---|---|
| five models run | **confirmed** -- Gemma 2, Qwen3-30B, Qwen2.5, OLMoE, TinyLlama |
| expert streaming is lossless | **confirmed** -- identical at 128, 64, 32, 16, 8 slots |
| cold start 174 ms | **confirmed, after fixing a bug** |
| two GPUs ~2x | **confirmed** -- 137.586 and 137.581 tok/s concurrently |
| batched kernels bit-identical | **confirmed** |
| `serve` output wrong | **confirmed** -- and still wrong at batch 1 |

## The bug: a dead holder was indistinguishable from no holder

Measuring the cold start gave **980 ms with `ZERU_WEIGHTD=1` set**,
against the 174 ms recorded earlier. The holder process had died but
left its socket file behind, so the client's connect failed, and the
fallback to uploading was silent by design.

That design was wrong. A missing holder should be silent -- the daemon
is optional -- but a *stale* one is a broken configuration the operator
should hear about, and its only symptom was a cold start five times
slower than expected with no explanation.

Now:

```
weight holder: /tmp/zeru-weights-0.sock exists but is not accepting
(Connection refused (os error 111));
the holder is not running. Uploading instead.
```

And the holder itself distinguishes the two cases: it refuses to start
if another holder is accepting on that socket, and removes the file
with a note if nothing is.

With a live holder, re-measured: **173.3 / 177.2 / 175.2 ms**, output
unchanged.

## What this says about the earlier number

174 ms was real when measured and is real now. It was reported without
noticing that the holder had to stay alive for it to hold -- which is
exactly the kind of gap that only shows up when someone asks for the
claim to be checked again.

## The holder's socket outlived the holder

Checking the fix found a second half of the same bug. The client now
reports a stale socket, but the holder was *creating* that state: a
unix socket file outlives the process that bound it, so every holder
that exited left a path accepting nothing.

The operator then sees a socket file and reasonably assumes a holder is
up. It is not, and the only symptom is a cold start five times slower.

The holder now removes its socket on the way out -- on return, and on
SIGTERM and SIGINT, which is how it is normally stopped. The signal
handler uses `unlink` and `_exit` directly rather than
`std::fs::remove_file`, since only async-signal-safe calls are legal
there.

Full lifecycle, measured end to end:

```
1. no holder:       uploaded in 912.8 ms
2. with holder:     uploaded in 173.7 ms
3. output:          549,220,16,198,422,8093,25,1698,549,220,16
4. after SIGTERM:   socket removed
5. client recovers: uploaded in 877.0 ms
```

**5.3x**, output unchanged, and the engine falls back cleanly when the
holder goes away. Step 5 is the one that matters: it is silent, because
a holder that shut down properly leaves nothing behind to warn about.

## Chasing serve's bug: two false leads, both from misaligned traces

`serve --batch 1` disagrees with `run` on the same prompt, so the defect
is in the batched pipeline rather than in batching. Two attempts to
localise it by comparing magnitudes both failed, and the failures are
worth recording because they were the same mistake twice.

**First**: `serve` reported `xn 0.00223` against `run`'s `0.27690`, a
124x gap that looked decisive. It was not: `serve` traced after the q/k
norm and `run` after the FFN, so the buffers held different things at
different points in the layer.

**Second**: tracing both immediately after norm1 gave `x 0.00042`
against `0.00532`, which looked like the embedding lookup. Also not:
`run`'s trace fires at `step + 1 == tokens.len()`, the last prompt
token, by which point `x` carries three tokens of accumulated residual.
`serve` traces its first step. Different moments again.

The two embedding kernels are arithmetically identical, line for line,
and both embed token 1 at step 0.

**What a comparison needs to be valid**: both engines at the same
sequence position, after the same operation, reading the same buffer.
Neither attempt had all three, and each produced a number that looked
like an answer. A magnitude comparison between two pipelines is only
evidence when the alignment is established first -- otherwise it
manufactures false leads at the rate of one per attempt.

`serve` remains wrong and `run` remains untouched: all models re-checked
after reverting the diagnostic hooks.

## Checking serve against ground truth, stage by stage

Comparing two pipelines produced two false leads. Checking one pipeline
against arithmetic the host can do exactly produces answers instead.
Each stage below is `serve`'s own buffer against a value computed from
the mapped artifact, at batch 1, step 0, token 1.

| stage | result |
|---|---|
| embedding lookup | **matches** the dequantised row exactly |
| norm1 | **matches** a host RMSNorm over the same `x` |
| q projection, row 0 | **matches** a host dot product over the same `xn` |
| attention output | **matches** `v` exactly -- softmax over one key is weight 1 |
| residual after attention | **matches** `embed + proj` within f16 rounding |

Five stages correct. The logits are finite and in a plausible range
(-14.3 to +10.1, same shape as `run`'s -14.6 to +8.7), so nothing is
catastrophically broken -- the defect is narrow and sits after the
attention residual.

What remains unchecked in that layer: the router, the expert matvecs,
the expert reduction, and the final norm and lm_head. The MoE path is
the obvious suspect, since it is where `serve` diverges most from `run`
structurally -- selections are strided per sequence, which at batch 1
should reduce to the same addresses but is the one piece of addressing
that has no single-sequence equivalent to fall back on.

**Why this technique works where the other did not**: there is one
right answer per stage, computed from the artifact. No alignment
between two engines to establish, so a mismatch is a defect rather than
a question about what was being compared.

## The bug: the router read f16 bits as f32

Continuing the ground-truth walk into the MoE found it in one step.

The router's **selections** were correct -- top-8 of its own logits,
matching a host sort exactly. Its **logits** were not:

```
  rlog[0] got 0.000000  want 1.213738
  logit range: -0.014 .. 0.000
```

`q4_matvec_batch_h` writes `__half`; `router_topk_batch` reads
`const float*`. Reading f16 bits as f32 produced values in
[-0.014, 0.000] -- small, finite, and ordered, so the selections looked
sane while being arbitrary. The same shape of bug as the lm_head one
fixed earlier, in a buffer I had not thought to check.

With two buffers and a widening pass:

```
  rlog[0] got 1.213867  want 1.213738
  logit range: -1.106 .. 1.214
```

## serve matches run

| batch | result |
|---|---|
| 1 | **matches `run` exactly** |
| 2 | matches |
| 4 | matches |
| 8 | matches |

`3,3,187,3,1552,310,247,806,14,10816,14511,273` at every width, and all
sequences within a batch identical to each other.

## Concurrency scales

OLMoE, 32 tokens per sequence:

| batch | aggregate | per user |
|---|---|---|
| 1 | 210.2 tok/s | 211.0 |
| 2 | 349.0 | 175.1 |
| 4 | 514.2 | 128.9 |
| 8 | **671.8** | 84.2 |

**3.2x aggregate at batch 8**, with per-user latency degrading
gracefully rather than collapsing. That is the property batching was
built for, and it is better than the 1.35x the matvec microbenchmark
predicted -- the microbenchmark measured one kernel, and a real step
amortises the whole launch sequence.

## Still failing

**Qwen3-30B emits zeros.** A real defect, not a stated limit, and the
same ground-truth walk will find it.

**TinyLlama refuses**: `serve needs a quantised embedding; use run`.
That is a stated limit rather than a bug -- its `embed_tokens` is BF16
and only `run` has the f16 lookup path.

Qwen2.5 and OLMoE both match `run`.

---

# Qwen3 batched: two bugs, both found by the same walk (2026-12-08)

The ground-truth walk passed every stage for Qwen3 -- embedding, norm1,
q projection, attention output, router logits all matched the artifact
exactly -- and step 0 produced the right token. Step 1 onwards was all
NaN.

**A per-head norm run over the whole projection.** Qwen3 norms each
attention head separately: the weight is `head_dim` long and applies to
every head, so a 4096-element q projection is 32 independent norms of
128. `serve` used the whole-projection kernel, reading 32x past the end
of the weight and mixing every head's magnitude into one scale. Step 0
survived because the residual is small; step 1 did not. Added
`rmsnorm_heads_batch`, grid (head, seq).

**Two match arms on the same pattern.** `OpKind::Prefetch if op.imm == 0`
appeared twice, and the first shadowed the second, so `qk_per_head` was
never set and the per-head kernel never ran. The compiler does not warn
about an unreachable guard clause, and the symptom -- `per_head false`
on a model that needs it -- was only visible once the binding was
printed.

## serve matches run

| model | batch 1, 2, 4, 8 |
|---|---|
| Qwen3-30B-A3B | **matches** |
| OLMoE-1B-7B | **matches** |
| Qwen2.5-0.5B | **matches** |
| Gemma-2-2b | refused: sandwich norms, use `run` |
| TinyLlama | refused: BF16 embedding, use `run` |

Both refusals are stated limits that name the alternative, not
failures.

## Concurrency

| batch | OLMoE agg | per user | Qwen3 agg | per user |
|---|---|---|---|---|
| 1 | 210.2 | 211.0 | 50.5 | 50.5 |
| 2 | 349.0 | 175.1 | 89.3 | 44.7 |
| 4 | 514.2 | 128.9 | 144.4 | 36.1 |
| 8 | **671.8** | 84.2 | **208.1** | 26.0 |

**3.2x on OLMoE, 4.1x on Qwen3** at batch 8, with per-user latency
degrading smoothly rather than collapsing. Both beat the 1.35x the
matvec microbenchmark predicted: that measured one kernel in isolation,
while a real step amortises the whole launch sequence across sequences.

## What the technique was worth

Five bugs in `serve`, all found by checking one pipeline against
arithmetic the host can do exactly, after two false leads from comparing
two pipelines against each other:

| bug | symptom |
|---|---|
| prompt never prefilled | attention read uninitialised pages |
| positions off by one | each step overwrote the previous token's KV |
| widening in place | f32 writes landed on f16 inputs |
| router read f16 as f32 | logits in [-0.014, 0], selections arbitrary |
| per-head norm over whole projection | correct at step 0, NaN after |

Every one produced output that looked plausible rather than crashing.

---

# The tokenizer goes in the artifact (2026-12-08)

The format reserved a `tokenizer` section from the start and the
compiler left it empty, so every test used raw token ids typed by hand
and decoded outputs with Python beside the checkpoint. That is fine for
a benchmark and useless for a service: a server takes text.

| model | section |
|---|---|
| Qwen2.5-0.5B | 3.19 MB |
| Qwen3-30B-A3B | 3.19 MB |
| Gemma-2-2b | 7.61 MB |

**Byte-identical to HuggingFace** on the prompt used all session:

```
  zeru:      [9707, 11, 1246, 525, 498]
  reference: [9707, 11, 1246, 525, 498]
```

and all seven round-trip cases return their input exactly, including
`"unicode: café, naïve, 日本語"`, leading and doubled spaces, and the
empty string.

## What it is

Byte-level BPE, which is what Qwen2, Qwen3 and Gemma all ship: map
bytes into a printable alphabet, then merge pairs by learned rank.
Merges are stored as id pairs rather than strings, so the hot loop does
no string lookups.

Anything that is not ByteLevel BPE is refused at compile time with the
reason, and the artifact still builds -- usable with raw ids, which is
what everything did before this existed.

## Reading tokenizer.json without a JSON crate

Gemma's has 580,604 merges and 256,000 vocabulary entries. Pulling in a
parser would break the project's one standing rule, so `zeru-compile`
reads exactly the shapes this file uses: brace matching that respects
strings and escapes, `\\uXXXX` unescaping, and both merge encodings
(`"a b"` and `["a", "b"]`).

A tokenizer that is subtly wrong produces fluent nonsense exactly like
a wrong kernel does, and it would be blamed on the model -- which is
why the check is round-trip plus id equality against the reference,
not just "it parsed".

---

# An OpenAI-compatible server (2026-12-08)

Text in, text out, over HTTP, with the batching engine underneath.

```
POST /v1/completions  {"prompt":"The capital of France is","max_tokens":16}
  -> " Paris. The capital of the United States is Washington..."
```

| endpoint | |
|---|---|
| `POST /v1/chat/completions` | messages -> reply, ChatML template |
| `POST /v1/completions` | prompt -> continuation |
| `GET /v1/models` | what this process serves |
| `GET /health` | |

`"stream": true` switches either completion endpoint to
`text/event-stream`, one chunk then `[DONE]`.

The response parses as a real `chat.completion`: id, object, model,
`choices[0].message.role`, `finish_reason`, `usage`. A client written
against the OpenAI API reaches it without changes.

Four concurrent requests were answered independently, each with its own
continuation -- the scheduler admitting them into one batch is what
makes that one GPU pass rather than four.

## Hand-rolled, like the rest

The subset a client needs is small: parse a request line and headers,
read a Content-Length body, answer with JSON or SSE. A web framework
would have broken the project's one standing rule for no benefit.

## Three decisions worth stating

**The engine owns the GPU and never blocks on a client.** Requests
arrive on a channel; the loop drains what is queued, admits what fits,
and sends finished sequences back on their own reply channel. A client
that disconnects drops its receiver, which the loop ignores.

**Out of pages is back-pressure, not an error.** A request that cannot
be admitted stays queued for the next step.

**Stop tokens are read from the tokenizer, not hardcoded.** The
spelling differs by family -- `<|im_end|>` on Qwen, `<end_of_turn>` on
Gemma -- and a name is only accepted when the vocabulary holds it as a
single token. A multi-token match would mean stopping on ordinary text.

## What is honest about the streaming

The SSE framing is correct and a client consumes it, but the engine
answers when a sequence retires, so the content arrives as one chunk
rather than token by token. Real incremental streaming needs the loop
to publish each step to the waiting request; the protocol work is done
and that is the remaining piece.

Chat uses a ChatML template rather than the model's own, since Zeru
does not carry Jinja templates. A model with a different template
produces worse output, not wrong output, and `/v1/completions` is there
for callers who want exact control.

---

# Zeru's own quantizer (2026-12-08)

Until now Zeru consumed MLX-made 4-bit checkpoints and could not
produce one, so MLX stayed in the pipeline -- the gap most at odds with
"no third-party dependencies". This closes it.

```
model.embed_tokens.weight: 32000x2048, BF16 -> 4-bit g64
  error 9.008%
  131.07 MB -> 36.86 MB (3.6x smaller)
```

A real BF16 tensor, quantised by us and measured against the original.

## 9% is the right answer, not a bug

My first test asserted 1-3% and failed at 8.9%. The threshold was
wrong. Four bits is 16 levels over a group's full range; for roughly
normal weights that range is about six sigma, so a step is 0.4 sigma
and the RMS error is step/sqrt(12), near 0.115 sigma. Confirmed
independently across group sizes:

| group | error |
|---|---|
| 32 | 7.81% |
| 64 | 8.76% |
| 128 | 9.78% |

The measured 9.008% on a real embedding sits exactly where the
arithmetic says it should.

## The scheme, read off the kernel rather than assumed

`q4_dot8_off` computes `value = nibble * scale + bias`, nibble k at
bits 4k, eight per u32. Affine rather than symmetric: a symmetric
scheme wastes half its range on a distribution that is not centred, and
weight rows rarely are. The cost is one extra f16 per group -- 2 bytes
per 32 of payload.

**Scale and bias are rounded to f16 before quantising against them.**
The kernel reads f16, so fitting in f32 and rounding afterwards would
leave every weight in the group biased by the rounding error.

## Nine tests, including the ones that catch real mistakes

Values already on the grid come back exactly. A constant group gets
scale 0 and dequantises exactly without dividing by it. Nibble k lands
at bits 4k, which a reversed loop would break. An infinity in a group
does not collapse its neighbours. A shape the kernels cannot address is
refused rather than padded.

f16 conversion is hand-written and tested at the edges -- overflow to
inf, underflow to zero, NaN, and subnormals, which is where such a
converter usually breaks.

## What the MLX comparison does and does not say

Requantising MLX's own output gives 4.3-4.9%, which is requantisation
loss rather than a defect: their reconstruction has already lost 9%,
and ours loses again on top. The number that matters is the 9.008%
against an original that was never quantised.

The pipeline no longer needs MLX.

## Wired in: a raw HuggingFace checkpoint compiles

```
Qwen/Qwen2.5-0.5B-Instruct, BF16, straight from HuggingFace
  0.95 GB -> 0.48 GB in 6.7 s
```

No MLX anywhere in that path. The artifact serves over HTTP:

```
"The capital of France is" -> " moving to the capital of Belgium on their 100th"
"Name a color."            -> "The color you're looking for is \"Blue\""
```

Coherent English from a model Zeru quantised itself.

The continuation differs from the MLX-quantised build of the same
model, which is expected: two quantisations of the same weights are two
different models under greedy decoding, and 9% per-weight error is
enough to diverge within a few tokens.

## The bug: tied embeddings

The first attempt ran at full speed and emitted garbage. `inspect`
showed why:

| | ours | MLX |
|---|---|---|
| `QuantTable` | w 272.3 MB, s 0.0, b 0.0 | w 68.1 MB, s 4.3, b 4.3 |

272.3 MB is `151936 x 896 x 2` -- the embedding stored as f16, which
was deliberate: its lookup is a row copy, so quantising costs accuracy
on every token and buys only size.

That exception does not survive **tied embeddings**. Qwen2.5 ties
`lm_head` to `embed_tokens`, so the tensor left full precision is the
one the lm_head matvec unpacks as nibbles. Quantising it when the
weights are tied gives 68.1 MB with scales and biases, matching MLX
exactly, and the model generates.

An exception that is correct in isolation can be wrong once another
part of the model shares the tensor.

## Structure

The copy list gained a third field saying what to write: `Copy`, or one
of `QuantWeight` / `QuantScales` / `QuantBiases`. Quantising produces
three parts from one source, so the result is cached between them --
a 151936 x 896 embedding is 136M values and computing it three times
would be minutes rather than seconds.

MLX-quantised models are untouched: Qwen3, OLMoE, Gemma 2 and TinyLlama
all emit the same tokens as before.

## SSE streams token by token

The engine publishes each token the step it is sampled rather than
handing over the whole vector when the sequence retires. The reply
channel carries an `Event` -- a `Token` per step, then `Done` -- so a
streaming client sees text as it is produced and a non-streaming one
collects until `Done` and answers once, as before.

Measured by timestamping each SSE chunk as it arrives:

```
92 chunks over 0.306 s, first at 0.000 s, ~3 ms apart
```

One chunk per decode step. A buffered reply arrives at a single
timestamp; this does not.

Four concurrent streams through the one batched engine returned four
distinct replies with no cross-talk, in 0.49 s. One of them ended after
2 chunks on its own stop token, which is the sequence terminating
rather than the stream truncating.

## The bug: a character is not a token

The obvious incremental decoder is to decode the growing token prefix
to a `String` each step and send whatever is new. It passes on English
and on Japanese and fails on emoji:

```
non-stream: 'Sure! Here are three emojis and names:\n\n🌟🌟🌟 - 🌓 - | - |...'
streamed  : 'Sure! Here are three emojis and names:\n\n🌟🌟🌟 - �'
```

A four-byte character arrives as several tokens. Decoding a prefix
that ends mid-character repairs the partial bytes to U+FFFD -- and
that replacement *disappears* once the next token completes the
character, so the new text is not an extension of the old. The prefix
diff then finds nothing, the position never advances again, and the
stream stalls after emitting a replacement character.

The fix diffs bytes, not strings: `decode_bytes` returns the raw bytes
with no repair, where a prefix stays a prefix. New bytes are held until
they form whole characters, since SSE carries JSON and JSON must be
valid UTF-8.

Streaming and non-streaming now agree character for character on all
four probes, emoji included.

Worth noting what caught this. Timing the chunk arrivals proved the
tokens were being published per step -- which was the feature -- and
said nothing about whether the text was right. Comparing the two
routes against each other is what found the bug, because they decode
by genuinely different paths and only agree if both are correct.

## A second tokenizer family, and a second architecture quantised

Claiming the quantiser was done rested on one model. Five of the six
checkpoints on the box were already MLX-quantised, so our quantiser had
only ever run on Qwen2.5. Downloading raw TinyLlama-1.1B tested the
other branch of the tied-embedding rule:

```
TinyLlama-1.1B-Chat, BF16, raw from HuggingFace
  2.1 GB -> 0.71 GB in 12.6 s
```

Its embeddings are untied, so `QuantTable` correctly stays f16 (131.1
MB = 32000 x 2048 x 2, no scales) while every matrix is quantised. The
rule discriminates both ways.

Two things had to be built before it would serve.

**A batched f16 embedding lookup.** `serve` refused every
full-precision embedding with "use `run`", because only the single
sequence path had that kernel. Since untied embeddings are the common
case, that refusal covered most models. `embed_lookup_f16_batch` is the
gather the quantised batched kernel already was.

**SentencePiece.** With the kernel in, TinyLlama generated this:

```
'caph<|assistant|><0x0A><0x0A>The▁word▁"Ghoul"▁comes▁from▁the▁French'
```

Every token correct, every separator showing through. Both families are
BPE and merge identically; they differ only in how a token's bytes
become text. The checkpoint declares which:

| | decoder | byte_fallback |
|---|---|---|
| Qwen2.5 | `ByteLevel` | false |
| TinyLlama | `Sequence` | true |

So the compiler reads the declared decoder and records the family in
the artifact, and the runtime decodes by that family's rules: U+2581 is
a space, `<0xNN>` is a raw byte, and one leading space is stripped.
After that:

```
"The capital of France is" -> ' a city that has been through many changes
                               over the centuries, but it remains true to
                               its roots by preserving its traditional
                               architecture'
"Water boils at"           -> ' 100°C.\n\n4. Add the chicken broth and let
                               it simmer for 1'
```

Right answer, right spacing, and a multi-byte degree sign that
round-trips.

The byte-level models are unchanged across the format bump: Qwen2.5
emits the same two continuations as before, and streaming still matches
non-streaming on all four probes.

One diagnostic cost worth recording. A stale v1 artifact reported
`serving HTTP needs a tokenizer in the artifact`, because the loader
discarded the parse error with `.ok()`. The section was there; it was a
version mismatch. It now says `tokenizer v1, this build speaks v2`.

## Gemma 2 serves: four bugs between a correct engine and a correct reply

`serve` refused Gemma with "use `run`". Removing that refusal needed a
batched `norm_then_accum` and the pre/post-feedforward norm offsets --
and then exposed three more, each of which produced output that looked
like a broken model.

**The pre-attention norm ignored `(1+w)`.** Gemma stores norm weights
as `w - 1`. `serve` passed a hardcoded zero for `offset_one` at the
pre-attention and final norms, so all 26 layers normalised by the wrong
weight. Garbage from the first token.

**The dense FFN ran SiLU.** `run` reads GeLU-vs-SiLU from the tape;
`serve` hardcoded `gelu = 0`. Output became individually plausible
tokens and collectively degenerate text.

**The encoder dropped the BOS.** Gemma's post-processor prepends
`<bos>`, which our encoder did not. The ids were all valid and decoded
cleanly; the model simply generated badly. The artifact now carries the
post-processor's prefix (ZTOK v3).

**`</s>` became a stop token.** Gemma declares `</s>` at id 213 with
`"special": false` -- an added token that is ordinary text. The
compiler stored every added token as special, so a common piece of text
ended every generation and chat replies came back empty.

Two more came out of the same work:

- Special tokens were matched *after* SentencePiece normalisation, so
  `<end_of_turn>` became `▁<end_of_turn>`, which is in no
  vocabulary: one id turned into seven pieces and the chat template
  stopped working. Specials are now matched on the raw text, and the
  normaliser's U+2581 is prepended per segment rather than once.
- `stop_ids` probed for special tokens by calling `encode` and
  accepting a single id. Once encode prepended the BOS, every name came
  back as two ids, so every stop token was dropped. It now looks them
  up directly.

### How it was found

Three fixes in a row were made by reading code, and each changed the
output without landing it -- the same pattern that wasted time on
`serve` before. What ended it was a measurement: the same per-layer
residual RMS printed from both binaries, on byte-identical token ids.

```
            run        serve
  L0     1.265737    1.265695
  L1     0.861573    0.861385
  L2     1.303185    1.303227
```

Agreement to four decimals is f16 rounding, which said the layer
arithmetic was already right and moved the search to the tokenizer,
where the remaining three bugs were.

Comparing against `run` on the *same text* had been misleading, because
`run` takes token ids and the HTTP path takes a string: the two were
running different prompts. `serve --prompt` now accepts raw ids for
exactly this reason.

### Where it lands

```
run  , ids 2,714,6037,576,6081,603 -> 476,664,664,664,664,664,...
serve, same ids                    -> 476,664,664,664,664,664,...
```

Byte-identical. This prompt is degenerate on gemma-2-2b at 4-bit in
both paths, which is the model, not the engine -- `run` was the
reference all along. Under Gemma's own chat template the same artifact
answers in grammatical English:

```
'You are the best answer to the question, "What is the question?'
```

Weak, but varied and responsive: a 2B model at 4-bit, not a broken
kernel.

The chat template is now chosen from the model's own vocabulary --
`<start_of_turn>` means Gemma's format, `<|im_start|>` means ChatML --
rather than written as ChatML for every model.

## A version field that was not bumped

The regression matrix caught what it was built to catch. After the
Gemma work, four of five models refused to serve:

```
model-qwen25-raw     vocab truncated in token 0
model-tinyllama-raw  vocab truncated in token 1
model-qwen25         vocab truncated in token 0
model-olmoe          vocab truncated in token 0
model-gemma2         (worked -- it alone had been recompiled)
```

ZTOK v3 added a prefix count in the word where v2 kept the vocabulary
count. The version check exists for exactly this, but `TOK_VERSION` was
still 2: the bump had been written in an edit that aborted on an
earlier assertion, and nothing downstream noticed. So a v2 section
passed the version check and was parsed with the v3 layout, reading
151643 as a prefix length and walking off the end of the section.

Two fixes. `TOK_VERSION` is 3, so an older section is now refused by
name:

```
tokenizer v1, this build speaks v3
```

And the parser rejects an implausible prefix count outright. A
post-processor prepends a few tokens; a vocabulary-sized number in that
slot means an older layout being misread, whatever the version word
claims. That turns a silent misparse into a message that names the
cause even if someone forgets the bump again.

Worth noting what did and did not find this. Every unit test passed
throughout -- they build their own sections with the current writer, so
writer and parser agreed and the version word never mattered. Only
running real artifacts written by an older binary exposed it, which is
the case a self-consistent test suite structurally cannot reach.

## Sampling: temperature, top-k, top-p

`serve` loaded `argmax_batch` and nothing else, and the HTTP layer
silently ignored `temperature`, `top_p`, `top_k` and `seed`. A client
asking for temperature 0.8 got greedy decoding and no error -- the
worst kind of wrong, since it is indistinguishable from a confident
model.

`sample_batch` is one block per sequence: softmax with the max
subtracted (so Gemma's capped logits of 30 do not overflow), a top-k
floor, a top-p nucleus, then a draw against a running sum.

Greedy is a **separate branch**, taken before any sampling work, so it
is bit-for-bit the old kernel:

```
run   785,6722,315,9625,374 -> 7218,311,279,6722,315,32961,389,862,...
serve same ids              -> 7218,311,279,6722,315,32961,389,862,...
```

What the parameters do, measured:

```
greedy           ' moving to the capital of Belgium on their 10'
T=0.0            ' moving to the capital of Belgium on their 10'
T=1.0 top_k=1    ' moving to the capital of Belgium on their 10'
T=2.0 top_k=1    ' moving to the capital of Belgium on their 10'
T=1.5 top_p=.001 ' moving to the capital of Belgium on their 10'
T=1.0 top_p=0.5  ' the capital of France.\nDoes it follow that the Big'
T=1.0 top_p=0.9  ' in the form of a lowercase French word starting with $'
T=1.0 top_p=1.0  ' in the form of a pyramid when the surface of the'
seed 42 (twice)  identical, character for character
```

`top_k=1` is greedy at any temperature, which is the property that
says the cut is real: one candidate leaves nothing to sample.

### Cost

```
greedy            185 ms per 64-token request
T=1.0             371 ms
T=1.0 top_k=50    274 ms
T=1.0 top_p=0.9   278 ms
both              337 ms
```

1.5--2x greedy. Plain `T=1.0` is the worst case because no cut narrows
the set, so the serial scan walks all 151936 entries. Narrowing first
costs less than not narrowing.

### Three bugs, and what finding them cost

Sorting a 151936-entry vocabulary per token would cost more than the
matvec, so both cuts bisect on the logit *value* instead. Three
mistakes in that, each of which looked exactly like "the parameter is
ignored":

1. **Inverted bisection.** `count(x)` falls as `x` rises; the loop
   moved the bound the wrong way and converged on the permissive end.
2. **A bracket outside the data.** `lo` started at `-1e30`, so every
   midpoint sat below every logit: 24 halvings of a 1e30 range never
   reach the scale the data lives on. Bracketing by the batch's own
   minimum fixed it -- and the same `-INFINITY` start was still
   feeding the top-p bracket after the top-k fix, which is why top-p
   went on doing nothing for another round.
3. **A read of `sv[0]` without a broadcast.** Only thread 0 is
   guaranteed to see a completed reduction. The other threads branched
   on a partial sum, computed a different midpoint, and the next
   reduction mixed two thresholds -- a cut that depended on scheduling.

The first two were found by lifting the bisection into eight lines of
Python and printing the survivor count:

```
  top_k=1   floor=-5.96e22  survivors=124
  top_k=50  floor=-5.96e22  survivors=124
```

124 of 124 at every k, on the host, with no GPU involved. Reading the
kernel had already produced two wrong diagnoses; the toy answered in
one run.

A value-based cut cannot split ties, so a tied group is admitted
whole: `top_k=5` over twenty logits equal at 0.0 keeps 24, not 5. That
is a property of the method, not a defect, and it is in the kernel's
comment.

## Long prompts were silently truncated

The KV budget was sized from the `--tokens` flag alone:

```rust
let max_ctx = (per_seq + 16) as u32;   // 64 + 16 = 80, whatever the prompt
```

Every sequence got 80 tokens of context regardless of what it was
asked. A longer prompt overran its pages, the scheduler retired it as
`Finish::OutOfPages`, and nothing reported that -- the client received
a short answer to a truncated prompt, with no error.

It showed up as a time-to-first-token curve that stopped climbing:

```
  before             after
   25 tokens   97 ms    95 ms
  250 tokens  816 ms   691 ms
 1000 tokens 1112 ms  2989 ms
 2500 tokens 1113 ms  9032 ms
```

Flat beyond ~250 tokens because the work was not being done. The
honest curve is the slower one.

The budget now comes from the artifact's `max_seq_len`, capped by a KV
cache budget (`ZERU_KV_GB`, default 8 GB) so a 32k-context model at
batch 8 does not ask for more cache than the weights. A request that
still does not fit is **refused with a reason** rather than quietly
cut.

What it reads like, on a 600-token prompt ending in a question:

```
before: ''
after : ' Paris.\n1. What is the capital of France?\n2.'
```

## Chunked prefill: attempted, reverted

Prefill walks the prompt one token per forward pass, which is what
makes the corrected curve 9 s at 2500 tokens. The obvious fix is to
put several of a sequence's prompt positions into the idle slots of
the same pass: every per-slot input -- token, position, length, page
table -- is already an array, and attention masks by each slot's own
length, so no kernel has to change.

It produced wrong output, and the reason is structural rather than a
bug in the bookkeeping. Within one pass, slot *k* holds position *k*
and attends to positions 0..k-1, whose KV is written by that same
launch. The write lands before attention reads it, so the data is
there -- but a chunk slot's residual stream is its own, and the
sequence's own slot, running in the same pass, never sees the
positions the chunks just consumed. Prefill chunks have to complete
*before* the pass that continues the sequence, not beside it.

Reverted rather than left half-working. The two measurements that
located it are worth keeping:

- the CLI path (`--prompt`) agreed with `run` at batch 8, because the
  benchmark queues `b*2` requests and the batch is never idle -- so
  the test never ran the code it was meant to test;
- a 1-token prompt, where chunking cannot engage, also failed -- which
  looked like proof that chunking was innocent, and was actually a
  stale server process still listening on the port from before the
  rebuild.

Two measurements, both misread until the server was restarted under
controlled conditions.

## The scheduler owns the prompt

Prefill state lived in three places that the decode loop kept in step
by hand: `Batch` held how much KV existed and what a sequence fed
next, while a `prompt_left` map beside it held what was left to write.
Three call sites updated them independently, and prefill was got wrong
twice because they drifted apart.

`Seq` now carries `pending`, and `consume_prompt` is the single
operation the loop needs: it returns the next prompt token, or None
once the prompt is resident -- which is also the signal that a sampled
token is real output rather than something to discard. There is no
second map to disagree with.

`serve` matches `run` byte for byte at batch 1, 2, 3, 4 and 8.

## Multi-position prefill does not work, and why

A prompt's tokens are all known in advance, so putting several of a
sequence's positions into one pass is the obvious speed-up. Every
per-slot input is already an array -- token, position, length, page
table -- and attention masks by each slot's own length, so it looks
like it needs no kernel change at all.

It fails, and the failure is uneven in a way that names the cause:

```
batch 2  7218,311,279,6722,...   correct
batch 3  1575,72,18,18,18,...    wrong
batch 5  7218,311,279,6722,...   correct
batch 6  7407,315,9625,374,...   wrong
batch 8  1660,6509,438,1660,...  wrong
```

Within one pass a layer writes KV and then attends, in that order, for
all slots at once. Slot *k* therefore cannot see what slots 0..k-1 of
the *same* pass wrote: its attention reads a page whose later entries
are whatever was there before. Which batch widths happen to produce a
correct token is a property of the prompt and the leftover memory, not
of the scheme.

Making it work needs the attention kernel to mask within a pass, so a
slot attends to earlier slots' freshly written K and V as well as the
cache. That is a kernel change and a real one; the scheduling trick
alone cannot get there.

So prefill stays at one position per pass, which is correct, and the
restructure above stands on its own: it fixed state that was genuinely
drifting.

## CUDA graphs: measured, slower, not used

The decode stack is ~12 kernels per layer over 24 layers -- roughly
290 launches to produce one token, against a 617 us step at batch 1.
At the measured ~1.87 us per launch that is most of the step, so
replaying it as one graph looked like the largest remaining win.

It is not. Captured per batch width and replayed:

```
         graphs      plain
batch 1  310 tok/s   396 tok/s
batch 4  649 tok/s   979 tok/s
batch 8  750 tok/s  1254 tok/s
```

The premise was wrong. `cuLaunchKernel` is asynchronous: the host
queues all 290 launches and returns, so submission already overlaps
execution and there is no stall for a graph to remove. The 1.87 us is
real but it is paid off the critical path.

A graph then *adds* cost. The sampling stage cannot be captured -- it
reads a fresh uniform draw and a per-request temperature every step --
so it stays on the null stream and has to read what the graph wrote,
which means a sync per step that plain launches never pay.

Two wrong turns on the way, both worth recording:

- The first capture stream was created with default flags, which
  implicitly synchronises with the null stream, serialising the graph
  against the sampling stage. Non-blocking lifted batch 8 from 652 to
  750 tok/s -- still below plain.
- Capture aborted every step with `cuCtxSynchronize: operation not
  permitted when stream is capturing`, which looked like a fundamental
  conflict. It was the per-layer RMS trace, which is off by default.

The capture hook stays in `device.rs`: `with_capture_stream` makes
every `Function::launch` capturable without each call site knowing,
which is the hard part. A fully captured step, sampling included, or
an event in place of the host sync could still pay -- but neither is
true today, and shipping a 40% regression because the theory was
appealing would not be.

## The attention kernel read past every head

`ATTN_DIMS_PER_THREAD` was 4, and the accumulator loops ran to that
constant rather than to `dpt = head_dim / 32`. Two things were wrong
at once:

- **head_dim 256 was truncated.** 32 threads x 4 dims = 128, so Gemma 2
  (head_dim 256) had the upper half of every head silently dropped. It
  is the only model above 128 -- Qwen 64, TinyLlama 64, OLMoE 128,
  Qwen3 128 -- which is exactly why Gemma alone produced degenerate
  text while the others looked fine.
- **head_dim 64 was overrun.** `dpt` is 2 there, but the loop ran to 4,
  reading and writing two dimensions past the end of every head. Every
  model was affected, just less visibly.

The constant is now 8 (enough for head_dim 256) and every loop runs to
the runtime `dpt`. A head wider than the accumulator returns early
rather than truncating, because output that is obviously wrong beats
output that reads as a bad model.

What changed:

```
gemma2     before: 476,664,664,664,664...   (degenerate)
           after : ':\n\nA.  London\nB.  Paris\nC.  Berlin\n'
           chat  : 'The capital of France is **Paris**. [flag]'

qwen25-raw before: ' moving to the capital of Belgium on their 100'
           after : ' located in which province?\nA. Normandy\n'

tinyllama  after : 'Paris. Paris is the capital of France.'
qwen25     after : ' Paris. It is the most important city in the world.'
olmoe      after : ' Paris.\n\nThe Louvre is a world-famous art museum'
```

A stop token inside the prompt also ended the sequence: `advance`
tested every fed token, and during prefill those are prompt tokens.
Gemma's chat template contains `<end_of_turn>` by construction, so
every chat request terminated at the template boundary and returned an
empty reply.

## Our quantiser against MLX's, measured

Judging the two by sample completions had said ours was worse
("Belgium" against "Paris"). That comparison was void: both were
running through the broken attention above. Dequantising each against
the same raw BF16 weights answers it properly.

```
relative RMS error against the raw BF16 weights
tensor                              ours      mlx
mlp.down_proj.weight               9.54%    9.68%
mlp.gate_proj.weight               9.12%    9.26%
mlp.up_proj.weight                 9.19%    9.32%
self_attn.k_proj.weight            8.99%    9.19%
self_attn.o_proj.weight            9.33%    9.46%
self_attn.q_proj.weight            9.85%    9.96%
self_attn.v_proj.weight            9.67%    9.80%
-----------------------------------------------------
mean over 7 tensors                9.38%    9.53%
```

Ours is lower on every tensor.

And ~9% is not a defect to fix: 4 bits is 16 levels across a group's
range, so for roughly Gaussian weights the quantisation noise floor is
step/sqrt(12) ~ 9.0% of sigma at group 64. Measured 9.38% is within 4%
of that floor. Getting materially below it needs more bits or a
different grid, not a better affine quantiser.

On the same prompts, after the attention fix:

```
                     ours                      mlx
"Water boils at"     ' 100 degrees Celsius'    ' 205 degrees Fahrenheit'
"2 plus 2 equals"    ' 4.'                     ' 3 plus what number?'
```

Both are 0.5B models at 4-bit and neither is reliable, but the earlier
claim that ours was the weaker one does not survive measurement.

## Both A100s: 2510 tok/s at 99.4% efficiency

`serve` takes `--device`, so two GPUs is two servers rather than one
stream split across both. Measured on the same artifact:

```
  solo (device 0)        1262.2 tok/s
  dev0 1255.6 + dev1 1254.4
  aggregate              2510.0 tok/s = 1.989x solo
  per-replica efficiency 99.4%
```

Both serve HTTP concurrently on separate ports, with identical output
and both GPUs showing resident memory:

```
  :8111 -> ' located in which province?\nA. Normandy\nB'
  :8112 -> ' located in which province?\nA. Normandy\nB'
  0, 2501 MiB    1, 2634 MiB
```

This matches the two-replica result from Dec 07 (`3fd6a47`, 99.4%)
and for the same reason: a decode step is memory-bound per GPU, so
independent replicas neither share nor contend. Tensor parallelism
would split one sequence across both, which lowers latency rather than
raising throughput, and costs an all-reduce per layer.

## CUDA graphs: a third attempt, and what actually blocks it

The case for capture got stronger, not weaker:

```
  per-step p50, batch 1..32:  610 us, flat
  roofline for 0.28 GB:       181 us
  OLMoE, 14x larger (3.89 GB): 539 us  <- FASTER than the small model
```

A step that does not change when the model grows 14x is not bandwidth
or compute. It is per-step fixed cost, which is exactly what a graph
removes -- and the Dec 06 commit `6eecf28` measured 144 -> 155 tok/s
when the whole loop was captured.

Three attempts have failed to reproduce that in `serve`:

1. Capturing only the layer stack: correct output, 40% slower. The
   uncaptured sampler reads what the graph wrote, so each step pays a
   host sync the plain path never pays.
2. Moving sampling parameters to device memory (`sample_batch_dev`)
   and the per-slot advance to a kernel (`advance_batch`): both landed
   and are committed, but capturing the full span still produced wrong
   output -- the four per-step uploads happen before the span, so a
   replay reuses the capture step's state.
3. Staging those four arrays in pinned memory and issuing the copies
   inside the span: still wrong, and per-step time now scales with
   batch (3171 us at b1, 31385 us at b32), which is the signature of
   re-capturing every step rather than replaying.

The pieces that landed are real and committed: a mixed-settings batch
now samples in one launch instead of one per sequence. The capture
itself is not working and is not shipped. What it needs is a step
whose device-side state is advanced entirely by kernels -- which is
what `advance_step` did for the single-sequence path in December and
what `advance_batch` is written for, but wiring it means the scheduler
stops being the source of truth for position and length, and that is a
larger change than it looks.

## CUDA graphs, fourth attempt: it works

```
         graphs     plain
batch 1   473.7     397.0   +19.3%
batch 8  1342.6    1259.2    +6.6%
batch 32 1600.9    1576.2    +1.6%
```

Output is byte-identical to `run` at every width, and every sampling
property still holds.

The gain is largest where the step is most dominated by fixed cost --
batch 1 -- and shrinks as real work per step grows, which is what a
launch-overhead fix should look like.

### What three attempts got wrong

The device buffers were never the problem. They are fixed allocations
made once, and a graph may bake in their *addresses*: only the
contents change per step. The mistake was putting the *copies* inside
the captured span. `copy_in` is a synchronous `cuMemcpyHtoD`, which a
capturing stream refuses -- so the span either aborted or recorded
nothing, and replays read whatever the capture step had left behind.

Moving every upload above the span fixed it in one change. The
sampling parameters and per-slot advance kernels built for attempts
two and three turned out not to be required for this -- though the
device-parameter sampler stands on its own, since a mixed-settings
batch now samples in one launch rather than one per sequence.

### Two bugs the tests caught after it started working

Both would have shipped as "sampling is ignored":

- **A graph captures the branch that was taken, not the branch.** The
  span picks `argmax` for an all-greedy batch and the sampler
  otherwise; keyed on width alone, the first step's choice replayed
  forever. The key is now width and sampling mode.
- **The uniform draws and per-slot parameters were still uploaded
  inside the span**, so the sampler read the capture step's randomness
  on every later token. Every temperature produced identical text.

Both were found by the same probe that checks `top_k=1` is greedy and
that a seed reproduces -- a test that asserts a *property* rather than
an output, which is what made it survive the change.

## Chunked prefill: TTFT 9032 ms -> 1966 ms

A prompt's tokens are known in advance, so they need not take one
forward pass each. While a sequence is writing its prompt the pass
belongs to it alone: every slot takes one of its consecutive
positions, sharing its page table row so the KV lands in its own
pages.

```
time to first token, batch 32
   250 tokens   ~700 ms  ->   174 ms
  1000 tokens   2989 ms  ->   696 ms
  2500 tokens   9032 ms  ->  1966 ms   (4.6x)
```

`serve` matches `run` byte for byte at batch 1, 2, 3, 4, 8 and 16, and
every sampling property still holds.

### Why it works now and did not before

This attempt did not need a new kernel. `append_kv` already runs
immediately before attention within each layer, so a slot DOES see the
K and V that earlier slots of the same pass just wrote, and each
slot's `lengths` entry is one past its own position -- which is
exactly the causal mask. The mechanism was always there.

What was missing is that four call sites passed `n`, the number of
SEQUENCES, where a prefill pass runs `nb_run` slots:

- `append_kv(..., n, ...)` stored only slot 0's KV, so every position
  after the first was never written at all.
- `half_to_float(&oh, &proj, n * dm)` widened only the first slot's
  attention output; the rest of the prompt's residual stayed as
  whatever the f32 buffer held.
- the final softcap and the sampler ran over `n` rather than the
  pass's width.

The first three are invisible when the batch is full -- `nb_run == n`
then -- which is why the CLI benchmark, which queues `width * 2`
requests, passed at every width while a single HTTP request produced
fluent nonsense. The benchmark could not reach the case it was meant
to cover.

### What the failure pattern was telling me

Batch 2 and 5 correct, 3, 6 and 8 wrong, across three earlier
attempts. I read that as evidence of a race between slots in one pass
and concluded the attention kernel needed a within-pass mask. It was
simpler: those are the widths at which `nb_run` and `n` happen to
differ for a 5-token prompt. The uneven pattern was arithmetic, not
concurrency.

## Two constants that were never the model's

`rope_theta` was hardcoded to 10000.0 and `rms_norm_eps` to 1e-5.
Neither is a constant of the architecture; both come from the
checkpoint, and our five models disagree:

```
  model-qwen25-raw     rope_theta=1000000.0   rms_eps=1e-06
  model-tinyllama-raw  rope_theta=10000.0     rms_eps=1e-05
  model-gemma2         rope_theta=10000.0     rms_eps=1e-06
  model-olmoe          rope_theta=10000.0     rms_eps=1e-05
  model-qwen3          rope_theta=1000000.0   rms_eps=1e-06
```

So Qwen2.5 and Qwen3 were running with a RoPE base 100x too small --
every position rotated by the wrong angle -- and three of the five
were normalising with the wrong epsilon.

Both now live in the header (format v3) and are read from
`config.json`, with a load-time check that refuses zero, negative or
non-finite values: a zero rope_theta divides by zero in the angle and
a zero epsilon makes RMSNorm blow up on a zero row, so NaN rather than
a wrong number.

What it changed, on Qwen2.5:

```
  hardcoded 1e4: ' located in which province?\nA. Normandy'
  correct   1e6: ' located in which region?\nA. Provence-Alpes'
```

Both fluent. The correct one is better: "region" is the right term for
France, and Provence-Alpes-Cote d'Azur is a real one. That is the
signature of this bug class -- the output never looks broken, it is
just quietly worse, which is why a hardcoded constant can survive
weeks of testing.

`run` and `serve` still agree token for token.

### What else was hardcoded, and why it stays

- `page = 16` -- the KV page size. A free parameter of the engine, not
  a property of any model; changing it is a tuning decision.
- `n_chunks = (max_ctx / 32).clamp(4, 32)` -- derived from context,
  already adaptive.
- `prompt_stride = 2048` -- a staging buffer bound, not model data.
- `ZERU_KV_GB` default 8.0 -- a budget the operator sets.

The distinction that matters: a number that belongs to the MODEL must
come from the artifact, because getting it wrong produces fluent
nonsense. A number that belongs to the ENGINE can have a default,
because getting it wrong produces a visible refusal or a slow run.

## Mistral-7B: an architecture we never designed for

```
Mistral-7B-v0.1, raw BF16 from HuggingFace
  14 GB -> 4.26 GB in 67.9 s      (our quantiser, no MLX)
  195.5 tok/s at batch 8
```

```
"The capital of France is"     'a city of romance, fashion, and art.'
"Water boils at"               '100 degrees Celsius, right?'
"The three primary colors are" 'red, yellow, and blue.'
```

`run` and `serve` agree token for token. The tokenizer prepended its
BOS correctly, which is the SentencePiece path added earlier today
meeting a model it had never seen.

Nothing was written for Mistral. It worked because the compiler probes
the checkpoint rather than matching a name: `model_type` is
load-bearing in exactly one place -- Gemma's two scaling quirks, which
are not expressible in config.json -- and everything else is read from
what the tensors actually are. Whether q/k/v carry a learned bias,
whether q/k norms exist and are per-head or full-width, dense versus
MoE, GeLU versus SiLU, tied embeddings: each is a question asked of
the checkpoint.

## Phi-3: refused, cleanly, for a real reason

```
model: phi3 (32 layers, d_model 3072, 1/0 experts, vocab 32064)
  attention: 32 heads / 32 kv, head_dim 96
build failed: missing 'model.layers.0.self_attn.q_proj.weight'
```

Phi-3 fuses its projections: one `qkv_proj [9216, 3072]` where Llama
ships three `[3072, 3072]`, one `gate_up_proj [16384, 3072]` where it
ships two. Both are contiguous row partitions, so the halves are
reachable -- but a fused tensor is not a rename, and the name map that
handles three other layouts cannot express a split.

The reader now takes a `#start:end` suffix. Eleven other sites resolve
a shape through `.info()` and need the same awareness before a fused
checkpoint compiles, so this is recorded as a known half-day rather
than shipped half-wired.

Worth noting what the refusal got right on the way past: it parsed the
config, read the tokenizer, reported `head_dim 96` correctly -- which
exercises the dims-per-thread fix from earlier today -- and then named
the exact missing tensor instead of panicking.

### Architectures proven end-to-end

| architecture | type | model |
|---|---|---|
| llama | dense | TinyLlama-1.1B |
| mistral | dense | Mistral-7B-v0.1 |
| gemma2 | dense | gemma-2-2b |
| qwen2 | dense | Qwen2.5-0.5B |
| qwen3_moe | MoE | Qwen3-30B-A3B |
| olmoe | MoE | OLMoE-1B-7B |

Dense and MoE, MHA and GQA, head_dim 64/96/128/256, tied and untied
embeddings, both tokenizer families.

## Phi-3 works: fused projections split at compile time

```
Phi-3-mini-4k-instruct, raw BF16
  7.2 GB -> 2.29 GB in 50.1 s
  353.2 tok/s at batch 8
```

```
"The capital of France is"     'Paris.\n\n\nThis statement is factually correct.'
"Water boils at"               '100 degrees Celsius.'
"The three primary colors are" 'red, blue, and yellow.'
```

`run` and `serve` agree token for token.

Phi-3 ships one `qkv_proj [9216, 3072]` where Llama ships three
`[3072, 3072]`, and one `gate_up_proj [16384, 3072]` where it ships
two. A tensor name may now carry a row range -- `qkv_proj#0:3072` --
and one accessor, `info_of`, resolves it into the slice's own shape
and byte range. That is what let eleven call sites keep asking for a
shape without any of them knowing the tensor is fused.

The split comes from the head counts, not from thirds of the tensor:
under GQA the k and v slices are smaller than q, so `n_heads * head_dim`
then `n_kv_heads * head_dim` twice. Phi-3-mini happens to have 32 kv
heads, which would have hidden a thirds-based split; a GQA model would
not.

### The test prober said yes to everything

Three tests broke, and all three for the same reason the sandwich-norm
probe broke months ago: the fake `present` used in tests answers yes to
every tensor name. A checkpoint has q/k/v separately OR fused, never
both, so claiming both makes the layout probe choose the fused split
for a model that ships three tensors.

The exclusion list in `no_attn_bias` already carried this lesson for
Qwen2's additive biases. It now carries it for fused projections too,
and `bias_tensor_names_follow_the_projection` no longer passes a bare
`|_| true`.

One more trap inside the fix: `"qkv_proj".contains("q_proj")` is true,
so the Phi prober excluded the very tensor it existed to provide.
Matching on `.q_proj` with the separator fixes it. The real compiler
asks `st.info(name)` for an exact match and was never affected.

### Architectures proven end-to-end

| architecture | type | model |
|---|---|---|
| llama | dense | TinyLlama-1.1B |
| mistral | dense | Mistral-7B-v0.1 |
| phi3 | dense, fused | Phi-3-mini-4k |
| gemma2 | dense | gemma-2-2b |
| qwen2 | dense | Qwen2.5-0.5B |
| qwen3_moe | MoE | Qwen3-30B-A3B |
| olmoe | MoE | OLMoE-1B-7B |

## Group size is a real dial, measured

Group size already flowed from the artifact into the kernels -- nothing
hardcoded 64 -- but nothing ever varied it, so it had never been run.
`ZERU_GROUP` now selects it at compile time, and it works end to end:

```
group sweep, our quantiser against the raw weights (Qwen2.5-0.5B)
  group    rel RMS  bytes/weight  vs group 64
     32      8.07%         0.625      -14.0%
     64      9.38%         0.562        0.0%
    128     10.69%         0.531      +13.9%
    224     11.79%         0.518      +25.6%
```

On the GPU, group 32 against group 64:

```
  artifact      0.312 GB      0.281 GB     (+11%)
  throughput    1542.9        1552.5 tok/s (same)
  "The capital of France is"
    g32  ' Paris, and the capital of the United States is Washington'
    g64  ' located in which region?\nA. Provence-Alpes-Roumagne'
```

`run` and `serve` agree token for token at group 32. The smaller group
answers the question; the larger one deflects into a quiz. One prompt
is not an evaluation, but 14% less quantisation error for 11% more
bytes and no throughput cost is a trade worth having available.

That makes the planner's missing input real: it can already see VRAM,
RAM and disk, and now there is something to choose with it.

### Three bugs found on the way

- **`dequantise` indexed past its scales.** `cols / group` truncates,
  so a group that does not divide the row leaves the last partial
  group without a scale. `quantise` already refused that; `dequantise`
  did not, and a `Quantised` built from a checkpoint's own scales --
  which is how qcompare reads MLX -- never goes through `quantise`.
- **MLX's scales are fixed at one group.** A `[896, 14]` scales tensor
  for an 896-column row IS group 64. Sweeping the comparison across
  groups read those group-64 scales as group-32 and ran off the end.
  The head-to-head table is pinned to 64; the sweep varies only ours.
- **The store's cache probe ignored `ZERU_GROUP`.** `Arch::from_config`
  read it and the probe key did not, so a group-32 request returned
  the group-64 artifact already in the store -- silently, because the
  file is valid and its name says g64. Two paths computing the same
  thing have to read the same inputs.

## A GEMM for wide passes: faster prefill AND faster decode

`q4_matvec_batch_h` gives each (row, sequence) its own block, so a
weight row is read and dequantised once per sequence. `q4_gemm_batch_h`
reads it once for up to 16 sequences and reuses the eight dequantised
values across all of them.

Time to first token, measured with a validity check on every reply so
an empty answer cannot pass as a fast one:

```
                    matvec    gemm
  b8    250 tokens   207 ms   186 ms   -10%
  b8   1000 tokens   863 ms   777 ms   -10%
  b8   2500 tokens  2539 ms  2331 ms    -8%
  b32  2500 tokens  1965 ms  1708 ms   -13%
```

Decode gained more than prefill did:

```
  batch  8   1552 -> 1738 tok/s   +12%
  batch 32   2922 -> 3476 tok/s   +19%
```

That was not the intent. The kernel was written for prefill, where one
sequence contributes many positions, but a batched decode step is also
a wide pass -- eight sequences against the same weight row -- and the
same reuse applies. Output is byte-identical to `run` at batch 1, 2, 4,
8 and 16, and all five models still serve unchanged.

The weight traffic falls by the pass width and the activation traffic
rises, which is the right direction: the weights are 4-bit rows
thousands of columns long, the activations are a handful of f16
vectors. `ZERU_NO_GEMM=1` runs the old kernel, which is how the two
columns above were produced.

Narrow passes keep the matvec. At batch 1 or 2 there is nothing to
reuse and the GEMM's register pressure is pure cost, so the switch is
at four.

## Cross-verification

Every claim re-checked, several against an implementation that shares
no code with the one being tested.

**`serve` matches `run`, all nine artifacts** -- gemma2, llama,
mistral, olmoe, phi3, three qwen2 variants and qwen3_moe. Byte for
byte, on ids produced by each artifact's own tokenizer.

**GEMM speed-up, three trials each.** Variance under 0.5%:

```
  b8  gemm  1740.6 1741.2 1741.5    matvec 1552.3 1552.7 1553.0  +12.1%
  b32 gemm  3477.3 3479.1 3479.6    matvec 2913.6 2922.0 2924.9  +19.0%
```

**Quantiser error, recomputed in Python.** A standalone script reading
the safetensors directly -- no Rust, no shared code -- dequantises
MLX's k_proj against the raw weights:

```
  ALL rows, hand-computed: 9.19%
  qcompare reported:       9.19%
```

A first attempt sampled every 37th row and got 8.80%. The 4% gap was
the sampling, not the tool; over all rows it is exact.

**Group-size trend, independently quantised.** The same script
quantises the raw tensor itself at each group:

```
  group  32:  7.84%     ours 8.07%
  group  64:  8.99%     ours 9.38%
  group 128: 10.10%     ours 10.69%
```

Ours is consistently ~0.3 points worse, and that is correct: the plain
Python keeps its scale and bias in f64, while we round both to f16
because that is what the kernels read. The trend -- smaller group,
less error -- holds in both.

**Time to first token, fresh server per measurement.** Within 2 ms of
the figures reported before: 186 / 778 / 2333 ms at batch 8, and
149 / 597 / 1709 at batch 32. Every reply checked non-empty.

**142 tests pass, 0 fail.**

## Built but not wired

Checking what was loaded against what was launched found four pieces
left behind by reverted experiments:

- `f_sample` -- the scalar-argument sampler, resolved at every startup
  and never launched. `sample_batch_dev` replaced it.
- `f_advance` -- resolved, never launched.
- `d_prompt` and `d_prompt_len` -- `b * 2048 * 4` bytes of VRAM
  allocated on every run for a device-side advance path that was never
  built. Nothing read them.
- `set_next` -- claimed as wired in an earlier summary, and absent: a
  revert had removed it.

All four removed. Output and throughput are unchanged: identical
tokens at batch 1, 4 and 8, and 1740.7 tok/s where the cross-verified
figure was 1740.6--1741.5.

Three kernels are now unreferenced and each carries a
`NOT CURRENTLY LAUNCHED` comment saying why it exists:
`advance_batch` for a step whose per-slot state lives entirely on the
device, `sample_batch` as the single-setting entry point into the same
`sample_body`, and `rmsnorm_batch_off` for the measurement recorded
above it. Deleting correct code to satisfy a grep loses the reason it
was written.

Worth noting what the check was. "Is CUDA complete?" was answered
several times by listing features, and every answer missed this,
because a feature list cannot see a buffer nothing reads. Comparing
the set of kernels DEFINED against the set LOADED, and the set loaded
against the set LAUNCHED, finds it in one pass.

## One command in front of twenty binaries

The engine had no entry point. A user needed to know which of `zeruc`,
`serve`, `run`, `inspect` or `plan` to invoke, and paste a full
artifact path -- `qwen3_moe-4b-g64-s8192-v3-34797d7ad8d34581.zeru` --
at each one.

```
  zeru                 what is here, and what it can do
  zeru ls              artifacts, with size and quantisation
  zeru get <repo>      fetch a checkpoint from HuggingFace
  zeru build <dir>     compile it, --group N to pick the quantisation
  zeru serve <name>    serve on :8080, OpenAI-compatible
  zeru chat <name> …   one prompt, one answer
  zeru show <name>     what is inside an artifact
  zeru rm <name>       delete an artifact
```

A name is the architecture, a file prefix, or six characters of hash:

```
  MODEL        QUANT         SIZE  ID
  qwen2        4b g32     0.31 GB  bd2110
  qwen3_moe    4b g64    17.18 GB  34797d
  phi3         4b g64     2.29 GB  1407af
  mistral      4b g64     4.26 GB  0f6469
```

`zeru chat phi3 "Water boils at"` returns `100 degrees Celsius.`

Three decisions worth recording.

**Ambiguity is an error, not a choice.** Three artifacts share the
architecture `qwen2`, so `zeru serve qwen2` lists them with their ids
and stops. Serving the wrong model produces fluent output and no
complaint, which makes guessing far more expensive than asking again.

**`chat` goes through HTTP, not the benchmark path.** `serve --prompt`
prints token ids, which is right for checking that two engines agree
and useless to a person. The HTTP surface already decodes, so `chat`
starts the server, asks, and shuts it down.

**`get` shells out to curl.** HuggingFace redirects to a CDN, and
getting redirects, resume and retry wrong leaves a truncated shard
that compiles into a corrupt artifact. The zero-dependency rule is
about the engine; reimplementing a download tool every machine already
has would buy nothing and risk that.

Eight command paths tested including every refusal -- ambiguous name,
unknown name, unknown command, missing argument. The engine is
untouched: 142 tests pass and the same tokens come out.

## The chain a developer walks: clone, install, get, build, infer

The README described a different project. It reported Apple Silicon at
89 tok/s, said "tokenisation is not implemented" -- it is, and has been
for days -- and pointed at `pack_experts` and `generate_streaming`
rather than `zeru`.

One line of it was actively wrong. It said:

```
cargo build --release
```

On a Linux host that builds `zeru-metal` and omits `zeru-cuda`
entirely, so a developer following the README gets no CUDA engine at
all. The A100 box only works because `Cargo-linux.toml` was copied
over `Cargo.toml` by hand, a step written down nowhere.

Rewritten, then **walked from a clean copy of the tree** with no
models and an empty store, on a model never compiled before:

```
  cp Cargo-linux.toml Cargo.toml
  cargo build --release          -> zeru, zeruc, serve

  zeru                           -> "no models yet", and what to type
  zeru get arnir0/Tiny-LLM       -> config, tokenizer, 26 MB of weights
  zeru build model-tiny-llm      -> 0.02 GB in 0.2 s
  zeru ls                        -> llama 4b g64  0.02 GB  d0aa06
  zeru chat llama "The capital of France is"
                                 -> "12th International and is the first…"
```

Every step ran. The last answer is nonsense because Tiny-LLM is a
1-layer 192-dimension toy -- the engine is right, there is nothing in
those weights -- which is the correct outcome for a test of the chain
rather than of a model.

Documentation drifts silently: nothing fails when a README goes stale,
so the only way to know is to follow it exactly, from a clean tree, as
a stranger would.

## Warnings the build had been printing all along

Twenty-two of them, carried for days. Most were cosmetic; three were
not.

**Two binaries named `zeru`.** `zeru-runtime` has shipped a binary
called `zeru` since the first commit -- an internal tool whose two
commands make a test artifact and time the cold-start path. The new
user-facing CLI took the same name, and cargo reported a filename
collision and wrote whichever linked last. Renamed to `zeru-dev`.

**A duplicate f16 converter.** `serve.rs` carried `half_to_f32` and
`half_bits_to_f32`, identical, one unused.

**`pqk` declared twice.** A tuple on one line and two singles on the
next, so the tuple's `pqk` and `pqk_on` were shadowed before first use
and only its `pqk_head` survived. It read as one declaration and was
two, with half of one silently dead.

Also removed: seven dead bindings in `run.rs` including a device
allocation nothing read, two unused crate dependencies, an unreachable
`_ => {}` over a nine-variant enum that was already exhaustive, and
`on_signal as usize` -- a cast of a function ITEM, whose address is
not guaranteed to be the code address the kernel needs, now cast
through a fn pointer.

Every crate now inherits `version`, `edition` and `license` from the
workspace rather than repeating them, which is what the manifest
warnings were about: the workspace values were dead, so a change to
one would silently not apply.

`Cargo-linux.toml` is regenerated from `Cargo.toml` and carries a note
saying so, because the two drifted -- the Linux manifest was missing
`zeru-compile` once before, which is how `cargo build -p zeru-compile`
came to fail on the A100 while working on the Mac.

Engine warnings: 22 to 8, the rest in test and benchmark binaries.
142 tests pass, all five models serve the same text, `run` and `serve`
agree token for token.

## A flag leaked into the prompt

`zeru chat` built its prompt by dropping any argument starting with
`--`. That drops the flag and keeps its VALUE, so

```
  zeru chat phi3 "Water boils at" --tokens 12
```

sent the model `Water boils at 12`, and it answered `0°C` -- a
continuation of "12", not of the question. Fluent, confident, and
about something nobody asked.

The fix skips the value with the flag. Both orders now work:

```
  zeru chat phi3 --tokens 12 "Water boils at"
    Water boils at 100 degrees Celsius.

  zeru chat phi3 "The three primary colors are" --tokens 12
    The three primary colors are red, blue, and yellow.
```

Worth noting how it was found: by reading the CLI's own output rather
than by a test. The eight-case sweep passed throughout -- it checks
exit codes, and a wrong answer exits zero. "120°C" looked plausible
enough to scroll past, and only stood out because the same model had
said "100 degrees Celsius" an hour earlier.

## A refusal that reached the log but not the client

`max_tokens: 999999` returned HTTP 200, an empty string, and
`finish_reason: "stop"`. The engine had refused it and said so on
stderr; the client saw a success that produced nothing, which reads as
the model having had nothing to say.

The comment at that branch already claimed "with the reason reaching
the client" -- it sent `Event::Done`, which is the normal end of a
generation. `Event::Refused(String)` now carries the reason, and the
non-streaming path answers 400:

```
  {"error":{"message":"1 prompt + 999999 new tokens exceeds the
             8192-token context","type":"invalid_request_error"}}
```

A streaming request is already past its headers, so it emits the
message as a final chunk and closes.

Hostile input, all answered rather than crashed: malformed JSON, an
empty prompt, an unknown route, and twenty concurrent requests -- 20
of 20 replied, and `/health` was still green afterwards.

### Two false alarms from my own test scripts

An earlier concurrency run reported "1 of 20 replied". That was twenty
background curls writing to one redirect, not a server fault; given
separate files it was 20 of 20.

Then the sampling probe reported every one of its ten cases FAILED,
which I read as having broken sampling. The script had a hardcoded v2
artifact path from before today's format bump, so the server never
started -- and the probe could not tell "server dead" from "wrong
answer", because both land in the same `except: print("FAILED")`.

Both scripts now resolve the artifact rather than naming it, and the
sampling probe checks the port before asking. A harness that cannot
distinguish its own failure from the system's will eventually report
one as the other.

## Test scripts that can fail, and that resolve what they use

Two faults, both of which produced a false report that was relayed as
fact:

**A hardcoded artifact path.** Every script named an artifact by its
full file name, which contains the format version. Today's bump to v3
invalidated all of them at once: the server failed to start and the
script reported the ENGINE as broken.

**A probe that could not fail.** `curl | python -c 'except: FAILED'`
prints the same word for a wrong answer, a dead server, a refusal and
a typo in the URL. Ten FAILEDs looked like a broken sampler and were a
stale path.

`scripts/harness.sh` fixes both. `artifact qwen2` resolves the newest
match in the store and lists what is there when nothing matches.
`start_server` waits for the port, gives up early if the process has
already died, and prints the log. `ask` distinguishes NO CONNECTION,
HTTP nnn, NOT JSON, REFUSED, NO TEXT FIELD and EMPTY REPLY.

`scripts/selftest.sh` checks the harness notices its own failures --
missing artifact, dead server, wrong port, refusal -- and it earned
its place immediately by catching a syntax error inside the harness on
its first run.

`scripts/check.sh` runs every stage in order and stops reporting
success the moment one fails.

### What the parity script found on its first run

```
  ok    mistral      0f6469  264,2990,302,21695,28725,8844,28725
  ok    olmoe        9d8f5e  7785,15,187,187,510,6100,39798
  ok    phi3         1407af  3681,29889,13,13,13,4013,3229
  ok    qwen2        e43cf7  7407,304,892,5537,5267,32,13
  FAIL  qwen3_moe    34797d
          run: 12095,13,3007,476,895,30,3007
          b1:  12095,13,15920,315,279,2701,374
```

Narrowed by bisection:

```
  run              12095,13,3007,476,895,30,3007
  b4 with GEMM     12095,13,3007,476,895,30,3007   agrees
  b4 NO GEMM       12095,13,15920,315,279,2701,374  differs
  b1               12095,13,15920,315,279,2701,374  differs
```

So the old `q4_matvec_batch_h` path is wrong on this model and the
GEMM added today is right -- which is why nothing caught it: the GEMM
engages at batch 4 and above, leaving only batch 1 on the broken path.
Dense models are correct on both paths, so it is MoE-specific, and the
router is the only matvec that is MoE-only.

Pre-existing, not introduced today, and only visible because the
parity check runs every artifact at several widths instead of one
model at one width.

## The Qwen3 parity failure, fixed

The GEMM runs at every batch width now, not only four and up. Parity
goes 8/9 to 9/9:

```
  run : 12095,13,3007,476,895,30,3007
  b1  : 12095,13,3007,476,895,30,3007    was 12095,13,15920,315,…
  b4  : 12095,13,3007,476,895,30,3007
  b8  : 12095,13,3007,476,895,30,3007
```

Bisection had already shown which kernel was at fault: batch 4 with
the GEMM agreed with `run`, batch 4 with `ZERU_NO_GEMM=1` did not, and
dense models agreed on both paths. So the fault is in
`q4_matvec_batch_h` and is MoE-specific -- the router is the only
matvec that MoE alone runs. Using one kernel everywhere removes the
disagreement rather than leaving batch 1 on the path that is wrong.

The matvec stays in the tree, unreferenced, with its measurement
intact. Deleting it would lose the comparison that found this.

## The suite was green while running zero tests

The first full run of `check.sh` printed

```
  === unit
    0 passed, 0 failed
```

and counted it as a pass. A non-interactive shell does not read the
profile, so `cargo` was not on PATH; the stage captured
`cargo: command not found` as its output, parsed zero tests from it,
and zero failures read as success.

Two changes. `scripts/unit.sh` has a floor -- fewer than 140 tests is
a failure whatever the failure column says -- and the harness exports
PATH for every stage. It now reports `142 passed, 0 failed (floor 140)`.

This is the third time today that a check could not distinguish its
own failure from the system's: the sampling probe with a stale
artifact path, the concurrency run with twenty writers sharing one
redirect, and now a test stage with no compiler. Each reported
something false in the direction that required no action.

## What runs without a GPU

Half of the CLI is plain Rust and runs anywhere; the engine is not.
Tested on a Mac with no CUDA:

```
  zeru get arnir0/Tiny-LLM     works   26 MB fetched
  zeru build model-tiny-llm    works   0.02 GB in 0.1 s
  zeru ls / show               works
  zeru chat / serve            needs an NVIDIA GPU
```

The compiler, the quantiser, the tokeniser and the store have no GPU
dependency at all. `serve` lives in `zeru-cuda` and binds the CUDA
driver, so on a machine without one there is nothing to run the model.

An artifact built on the Mac was copied to the A100 and served there:

```
  header: VALID (version 3)
  shape: 1 layers, d_model 192, 0/0 experts, vocab 32000
  generate: 278,7483,391,338,278,7483,391
```

So the quantiser is portable and the engine is not, which is worth
stating plainly rather than leaving a user to discover it from

```
  zeru: cannot start the engine: No such file or directory (os error 2)
```

That was the message. It named neither the missing file nor the
reason. It now says which commands work without a GPU, which do not,
how to build the engine on a CUDA host, and that the artifact just
built is portable.

Also fixes a build break: removing `Storage` from zeru-metal's
re-exports to silence an unused-import warning broke five binaries
that construct buffers with it. The warning was about the import in
`artifact.rs`; the fix had been applied to the export in `lib.rs`. It
went unnoticed because zeru-metal does not build on the Linux host
where the rest of the day was verified.

## Metal runs a v3 artifact, and disagrees with CUDA

Three changes were enough to get a dense model through the Metal
backend, which had only ever been given MoE:

**No `FfnDense` arm.** Metal built a layer on `MoeRoute` alone, so a
dense model produced zero layers and tripped
`tape layer count disagrees with header`. The arm is the MoE one minus
the router.

**`n_experts` of zero meant a zero-length buffer.** The router logits
buffer is sized by expert count. Dense is treated as one expert
selected with weight 1, which is the same arithmetic and keeps one
code path -- the same thing CUDA does.

**The router overwrote the dense selection.** With `sel = [0]` and
`selw = [1.0]` written at startup, the router kernel still ran,
dispatched over zero experts, and left a weight of zero behind. Every
FFN output was scaled to nothing, which came out as a string of zero
tokens rather than a crash. Skipping routing where there is nothing to
route fixed it.

```
  before: 0,0,0,0,0,0,0
  after : 11687,29892,28387,16981,384,1627,542    294.5 tok/s
```

So Metal executes a current artifact. It does not yet agree with CUDA
on what the answer is:

```
  one token, same artifact, same prompt
    metal: 14812,6468
    cuda:  1556,310
```

They differ at the FIRST token, so this is the forward pass and not
accumulated drift. Finding where is the next piece of work, and the
comparison is exactly the ground truth that found every engine bug on
the CUDA side -- a second backend makes it available for the kernels
themselves rather than only for `run` against `serve`.

## Metal: the embedding was read as nibbles

A model with untied embeddings keeps its table in f16 -- the lookup is
a row copy, so quantising it costs accuracy on every token and saves
nothing at the head. Metal had only `embed_lookup_off`, which unpacks
4-bit nibbles, so it read f16 bytes as nibbles and produced a vector
of the right shape and entirely wrong values. No crash, no warning,
and a divergence from CUDA at the first token.

`embed_lookup_f16` is the row copy, selected from the artifact: a
table with zero scales was left in full precision, so the runtime
never has to guess the family.

Verified against the file rather than against the other backend,
which is stronger -- both could have been wrong:

```
  metal embed[0..8] = [-0.001329422, -0.0017366409, -0.0009870529, …]
  file  embed[0..8] = [-0.001329422, -0.001736641,  -0.000987053,  …]
```

Also: `eps` and `theta` were hardcoded to 1e-5 and 10000.0, the same
two literals the CUDA side carried until today. Both now come from the
header.

The residual moved from 0.193105 to 0.160143 against CUDA's 0.115722,
so this was one of at least two differences and the stack still
disagrees. Checked and ruled out by reading: q/k norm is applied, GQA
is handled, SiLU is correct for this model. Metal has no GELU path at
all, which is a real gap for Gemma but not this divergence.

Not finished. What would finish it is the method that worked all day:
a trace at each stage of the layer rather than one at the end, so the
first stage that differs names itself instead of being guessed at.

## Metal agrees with CUDA

```
  metal: 338,278,1556,5972,322,1556,5972,310,278
  cuda:  338,278,1556,5972,322,1556,5972,310,278
```

Found by adding the same `ZERU_STAGE=<name>` trace to both runtimes:
each runs the forward pass up to a named stage, prints the first
values of the buffer it produced, and stops. The first stage that
differs is the fault, rather than the one guessed at.

```
  SAME  embed    -0.001329422, -0.0017366409, -0.00098705
  SAME  norm1    -0.18041992, -0.27807617, -0.12792969
  SAME  q        -0.002325058, -0.009651184, 0.037750244
  SAME  k         0.4038086,  -0.3334961,   0.27954102
  SAME  v        -0.07244873,  0.005168915, 0.15771484
  SAME  rope_q   -0.002325058, -0.009651184, 0.037750244
  SAME  attn     -0.07244873,  0.005168915, 0.15771484
  DIFF  layer
    metal  0.057678223, -0.07574463,  0.07324219
    cuda   0.080322266, -0.027282715, 0.04989624
```

Everything through attention matched; the first difference was after
the FFN. One place to look instead of six.

The cause: Metal treated every `Prefetch` op as the q/k norms and
ignored `imm`. A dense model's `down_proj` arrives on `imm == 1`, so
it was never bound -- the FFN ran with a down-projection offset of
zero and read whatever sits at the start of the weights section.
Finite, plausible, and wrong.

After binding it:

```
  metal layer: 0.0803833,  -0.027313232, 0.049926758
  cuda  layer: 0.080322266, -0.027282715, 0.04989624
```

Agreement to four decimals, which is f16 rounding between two
different GPUs rather than a difference in the arithmetic.

Three bugs closed this divergence in total: the missing `FfnDense`
arm, the embedding read as nibbles, and this. Each was invisible
because the failure was fluent -- a crash would have been easier.

CUDA is unaffected: 9/9 parity, 152 tests.

## Metal on a real model: Qwen2.5-0.5B

```
  metal: 7407,304,892,5537,5267,32,13,58329,763
  cuda:  7407,304,892,5537,5267,32,13,58329,763
```

24 layers, 896 d_model, GQA 14/2, tied embeddings, learned attention
biases. The earlier agreement was on a 1-layer 192-dimension toy,
which proved very little.

Two more bugs, both found by the stage trace.

**No attention bias.** Qwen2 adds a learned additive bias to q/k/v --
a different tensor from the `.biases` every quantised matrix carries.
It rides on `Prefetch imm == 2`, and Metal ignored `imm` the same way
it ignored `imm == 1` for the dense down_proj. The shader had nowhere
to put it either, so `OffQ4` gained a `bias` offset and a `has_bias`
flag.

**One struct, two definitions.** Adding that field to `OffQ4` in
run.rs and to `OffQ4` in matmul.rs left `OffQ4Embed` in model.rs at
the old layout. The host sends one struct to every offset-addressed
kernel, so `rows`, `cols` and `group` shifted eight bytes and the
embedding read garbage dimensions and wrote zeros:

```
  metal embed: 0.0, 0.0, 0.0, 0.0, …
  cuda  embed: -0.031982422, -0.00024414063, …
```

Every stage downstream was wrong, and the only visible symptom was
wrong tokens. The shader struct now says in a comment that it must
match the Rust one field for field, because nothing else enforces it.

With both fixed, every stage agrees and `layer` differs in the fourth
decimal -- `-0.38012695` against `-0.3803711` -- which is f16 rounding
between two different GPUs.

TinyLlama still matches, 152 tests pass.

## zeru get reported success on a truncated download

The checkpoint directory held 104 MB of a 950 MB model and `get` said
"have it", because a file was treated as complete when it was merely
non-empty. The compiler caught it:

```
  checkpoint: tensor 'model.layers.13.mlp.down_proj.weight'
    range 421394944..430111232 outside data of 93217248 bytes
```

That is the format doing its job, but the message points at a tensor
when the fault is a half-written file. `get` now reads Content-Length,
treats a file as complete only when the sizes match, resumes a partial
with `curl -C -`, and fails loudly when the finished size is wrong.

## MoE on Metal: OLMoE agrees, first try

```
  metal: 7785,15,187,187,510,6100,39798,310,247
  cuda:  7785,15,187,187,510,6100,39798,310,247
```

OLMoE-1B-7B: 16 layers, d_model 2048, 64 experts with 8 active, MHA
16/16, 3.88 GB artifact, 49.6 tok/s on an M-series Mac.

Six stages identical and `layer` differing in the sixth decimal --
0.0032100677 against 0.003211975 -- which is f16 rounding between two
GPUs rather than a difference in the arithmetic.

```
  SAME  embed  norm1  q  k  v  attn
  DIFF  layer    metal -0.002161026, 0.0032100677, -0.00949
                 cuda  -0.002161026, 0.003211975,  -0.009483
```

Nothing had to be fixed. That is worth stating because the two
previous models needed three bugs and two bugs respectively, all of
them silent: the MoE path turned out to be the part of the Metal
backend that was already correct, having been what it was originally
written for.

Three models now agree across backends:

| model | shape | result |
|---|---|---|
| TinyLlama-1.1B | 1 layer, dense, untied f16 embeddings | matches |
| Qwen2.5-0.5B | 24 layers, GQA, tied, attention bias | matches |
| OLMoE-1B-7B | 16 layers, 64 experts / 8 active, MHA | matches |

Still untested on Metal: sandwich norms, GELU (no path at all),
sliding windows, logit softcapping, fused projections. And this is
`run` only -- no batching, sampling, HTTP or chunked prefill, all of
which the CUDA backend has.

A note on the test count in the commit above: the run taken at commit
time reported 90 passed, 1 failed. Three re-runs since, one of them
deliberately under GPU load from a 40-token OLMoE generation, all
report 152 passed, 0 failed. The failing test did not name itself in
the captured output and has not reproduced.

Recording it rather than dropping it. A test that fails once and then
passes is either contention or a real race, and "I could not reproduce
it" is the honest state, not "152 tests pass".

---

## Head-to-head against vLLM 0.35.0 (2026-12-09)

A100 80GB PCIe, CUDA 12.0. Both engines int4, serialised on an idle GPU,
aggregate tok/s, best of 2 after a warm-up.

### Qwen2.5-0.5B -- vLLM with enforce_eager (CUDA graphs OFF)

  batch      zeru      vllm
      1     446.8      35.6
      8    1587.9     282.6
     32    2684.7    1105.9

### Mistral-7B-v0.3 -- vLLM with CUDA graphs ON

  batch      zeru      vllm
      1     116.4     215.9
      8     178.3    1629.9
     32     245.8    4937.2

We lose at 7B and the gap widens with batch. From batch 1 to 32 vLLM
gains 22.9x; we gain 2.1x. The finding is not that we are slower -- it
is that our batching barely scales at 7B. We are not keeping the GPU fed.

The 0.5B table flatters us twice over: enforce_eager cripples vLLM, and
at 0.5B per-step overhead dominates, which is the regime our design is
built for. Neither holds at scale.

### What does hold, at any size

  cold start   0.26s vs 17.7s          68x
  install      1.2 MB vs 9,596 MB   7,997x
  packages     0 vs 201

Both architectural: ahead-of-time compilation and no dependencies. No
amount of vLLM tuning changes either.

### Correctness, both int4, both sizes

  0.5B  zeru " Paris, and the capital of the United States is"
        vllm " Paris. The capital of the United States is Washington"
  7B    zeru "Paris"
        vllm " Paris, but the capital of the French Republic is"

### Method notes, learned the hard way

Four claims were made and withdrawn during this benchmark, every one a
measurement error rather than an engine fault:

  - "our output is wrong"      compared our int4 against vLLM's bf16
  - "throughput inverts"       read per-user tok/s as aggregate
  - "21x slower than vLLM"     both of the above at once
  - a 7B run discarded         nvidia-smi showed two processes at 100%

Rules the harness now enforces: every row states both engines'
precision; a crash prints FAILED rather than a time; the idle gate asks
nvidia-smi rather than pgrep, which matched the script's own command
line and deadlocked the run at 0% GPU.

### Why 7B throughput is low: the prefill pass serves one sequence

The 20x loss to vLLM at batch 32 is a scheduler bug, not a kernel one.
Four measurements, each killing a hypothesis:

  host wait            9 us/step, 0%     not waiting on the host
  per-seq cost b8->b32 6.0 -> 1.2 ms     kernels scale BETTER than linear
  p50 b8 vs b32        47.9 vs 38.0 ms   b32's median step is FASTER
  16 vs 64 tokens      p90 spike same    a fixed cost, not per-step

What survives: a ~184 ms stall paid once, at the start.

  batch  8   p50 47,899 us   p90  48,448 us   ratio 1.01
  batch 32   p50 38,009 us   p90 185,591 us   ratio 4.9

take_prefill (zeru-runtime/src/batch.rs) returns ONE sequence, and
serve.rs gives it the whole batch pass. At batch 32 that is 32 passes
with 31 of 32 slots idle; at batch 8 it is 8 passes, and the tail ratio
is 1.01 -- no stall at all, which is the control.

  steady-state at p50   32 / 0.038 s = 842 tok/s
  measured at 64 tokens               313 tok/s
  cost of the stall                   ~63%

The fix is to mix prefill into decode passes rather than monopolising
one -- vLLM's log in this very run says "Chunked prefill is enabled
with max_num_batched_tokens=8192". It is a change in zeru-runtime,
shared by both backends, and needs no kernel work.

Separately: paged_attention_batch launches 32 threads per block
(serve.rs:1061). On an A100 that leaves most of each SM idle;
FlashAttention uses 128-256. Independent of the above.

### Batched prefill: tried, measured, reverted

The diagnosis above said the ~184 ms stall was idle slots during
prefill, and that packing several sequences into one pass would remove
it. It was implemented, verified byte-identical, and measured:

  batch 32 solo     p50  91,688 us  p90 409,801 us  agg 212.3 tok/s
  batch 32 packed   p50 418,809 us  p90 421,228 us  agg  84.1 tok/s

2.5x WORSE. And the shape of the failure refutes the diagnosis: the
tail did not fall toward the median, the MEDIAN rose to meet the tail.
Idle slots cost nothing to fill; what actually costs is a pass that
spans many sequences' KV pages at once, and packing made every pass pay
what one pass in thirty-two used to.

Reverted to one sequence per pass. The packed path remains behind
ZERU_BATCH_PREFILL=1 so the result can be re-measured rather than
re-argued.

A second, worse finding: the SOLO baseline moved 2.4x between runs of
the same binary with the same flag --

  earlier   p50  38,009 us  p90 185,591 us  agg 314.6
  later     p50  91,688 us  p90 409,801 us  agg 212.3

So the original diagnosis rested on numbers that do not reproduce. No
further optimisation should be attempted here until a baseline is run
several times and its spread is known. Measuring once and building on
it is how this change got made.

---

## vLLM 0.35.0 head-to-head, on the FIXED engine (2026-12-09)

A100 80GB PCIe. Both engines int4 (ours MLX-affine, theirs AWQ). vLLM at
full strength -- no enforce_eager, CUDA graphs and torch.compile ON.
Median of 3, serialised on an idle GPU, correctness asserted before any
timing and a DIVERGED run reported as such rather than as a number.

Supersedes every earlier throughput table here: those were measured
before 9c0972b, when only the sequence in slot 0 was prefilled and the
other 31 of 32 decoded from an empty KV cache.

### Aggregate tok/s

  model  batch       zeru        vllm
  7B     1          121.0       214.1
  7B     8          168.7      1591.7
  7B     32         174.3      4795.7
  0.5B   1          468.0       460.1
  0.5B   8         1507.8      3258.4
  0.5B   32        1938.9     11089.1

### Precision-neutral

  cold start   0.26 s vs 17.7 s        68x
  install      1.2 MB vs 9,596 MB   7,997x
  packages     0 vs 201

### Correctness, both int4

  zeru 7B    264,2990,302,21695,28725,8844,28725,304,1524
  zeru 0.5B  12095,11,323,279,6722,315,279,3639,4180
  batch 32   all 64 sequences IDENTICAL

### The finding

Scaling batch 1 -> 32 on the 7B:

  vllm   214 -> 4796   22.4x
  zeru   121 ->  174    1.4x

At batch 1 we are competitive, and at 0.5B batch 1 we tie. The entire
loss is failure to exploit width. Step cost scales 3.85x for 4x the
work (p50 47.6 ms at batch 8, 183.3 ms at batch 32), which is what
running 32 matvecs instead of one GEMM over 32 rows looks like.

q4_gemm_batch_h exists and `wide` selects it unconditionally, so either
it is not a real GEMM or it is launched in a shape that serialises.
That is where the 27x lives.

### What is publishable

Cold start and footprint, both architectural and unaffected by any
vLLM tuning. Not throughput at width.

### Why vLLM is 17.7x faster at batch 32: tensor cores

Not scheduling, not batching logic, not bandwidth. Execution units.

vLLM prints what it selected:

  linear    | 128 | MarlinLinearKernel | layers[0-31] qkv/o/gate_up/down
  attention |  32 | FLASH_ATTN         | layers[0-31] self_attn

auto_awq.py repacks the AWQ checkpoint into Marlin's layout at load
time: a tensor-core int4 GEMM whose weights are permuted offline so the
dequantised values land where mma.sync fragments expect them.

The arithmetic proves it independently of the log. Mistral-7B at batch
32 is 461 GFLOP per decode step:

  vllm  4796 tok/s = 150 steps/s -> 69 TFLOPS
  zeru   269 tok/s = 8.4 steps/s -> 3.9 TFLOPS

Against the A100:

  fp32 CUDA core    19.5 TFLOPS   vllm would need 354%  IMPOSSIBLE
  fp16 tensor core 312   TFLOPS   vllm at 22%           plausible

So vLLM cannot be anywhere but tensor cores, and we are at 20% of the
CUDA-core peak -- respectable for a dequantise-heavy kernel. Our kernels
are near the ceiling of the units they use. The gap is 17.7x and the
tensor-core advantage is 16x.

That also bounds the FFN tiling win from the previous section: +52% was
all bandwidth had to give, because arithmetic was already the ceiling.

Closing it means a Marlin-class kernel -- mma.sync, offline weight
permutation, double-buffered shared memory. Months of work, and it buys
throughput at width only. Cold start (68x), footprint (7,997x) and batch
1 (within 1.8x) are unaffected either way.
