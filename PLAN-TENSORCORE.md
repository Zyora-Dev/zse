# Tensor-core int4 GEMM — plan

Everything below is measured on the A100 80GB PCIe in use, not quoted
from a spec sheet.

## The gap

```
mma.sync (raw instruction, no memory)   261 TFLOPS   verified working
fp32 CUDA cores                          19.5        what we issue today
                                         13.4x       unused
HBM                                    1935 GB/s     measured
```

One Mistral-7B FFN matmul at batch 32 (M=32, K=4096, N=14336):

| weights | bytes | at 1935 GB/s | ceiling |
|---|---:|---:|---:|
| fp16 | 117.4 MB | 0.061 ms | 62 TFLOPS |
| int4 | 29.4 MB | 0.015 ms | **248 TFLOPS** |

`mma.sync` gives 261 and int4 bandwidth allows 248, so an int4
tensor-core kernel is balanced on this chip. Neither unit idles. That
is the design point.

| | TFLOPS | % of 248 |
|---|---:|---:|
| zeru today (FMA) | 2.29 | 0.9% |
| naive WMMA, fp16, 40 lines | 12.29 | — (20% of fp16's 62) |
| vLLM / Marlin | 69 | 28% |
| ceiling | 248 | 100% |

The target is 0.9% -> ~28%, not 100%.

## Why this is tractable for us specifically

Marlin's one real trick is permuting weights so that after
dequantisation every value already sits in the register `mma.sync`
wants, with no runtime shuffle. vLLM must do that repacking **at load
time** because they consume other people's checkpoints.

We own the compiler. `zeru-compile/src/emit.rs` already decides weight
layout and `FORMAT_VERSION` already exists for layout changes, so the
permutation is a build-time change. Strictly less work than vLLM does.

## What we already have

- int4 affine quantisation, `value = nibble * scale + bias`
- compile-time control of weight layout
- format versioning for layout changes
- nvcc PTX pipeline
- `test_batch_kernels.rs` with a `compare()` harness for kernel-vs-kernel
  correctness at a given tolerance

## What is actually missing

```
ours:    d[k] = nibble*scale + bias;  t = fmaf(d[k], x[k], t);
Marlin:  d[k] = nibble*scale + bias;  mma.sync(acc, a, b, acc);
```

The dequantise half is identical. The difference is one instruction and
the register layout it demands: `mma.sync.m16n8k16` requires thread *t*
to hold specific elements. Values in the wrong thread need `__shfl`, and
those shuffles are what make naive attempts slower than plain FMA.

## Stages

Each stage is independently testable and independently shippable. No
stage begins before the previous one is verified.

### Stage 0 — a correctness harness for this kernel (half a day)

Before any kernel work. Extend `test_batch_kernels.rs`:

- a reference int4 GEMM on the host, f64 accumulation
- `compare()` the existing `q4_gemm_batch_h` against it at every shape
  the models actually use (M in 1,8,32; K,N from llama/mistral/qwen/gemma)
- assert a relative error bound, not an exact match

Why first: the new kernel must be judged against a reference, not
against the old kernel, or two wrong kernels agree.

### Stage 1 — WMMA int4, no permutation (3 days)

Dequantise a weight tile into shared memory as fp16, then
`wmma::mma_sync` over it. WMMA's `load_matrix_sync` handles the
register layout, so no permutation is needed yet.

- new kernel `q4_gemm_wmma`, selected only for M >= 16 and only for
  dense models, behind `ZERU_WMMA=1`
- Stage 0 harness must pass before it is measured
- expected 2.29 -> 10-12 TFLOPS

Risk: shared-memory pressure limits occupancy. Mitigation: tile K, which
is what the staging is for.

### Stage 1 RESULT — stop condition hit (measured)

Built, measured, and it does not pay. Two geometries:

| | TFLOPS | correctness |
|---|---:|---|
| 16x16 tile, dequantise per k-step | 3.52 | half the output zero |
| WKTILE=64, batch in 2 tiles of 16 | 3.05 | max rel diff 0.0010, correct |
| (FMA kernel it would replace) | 2.26 | — |
| (plain fp16 WMMA, same shape) | 12.29 | — |

Deeper K tiling made it SLOWER, which kills the "amortise the unpack"
theory: if dequantise frequency were the problem, reusing each slab
over four mma.sync instead of one would have helped.

The 4x gap to plain fp16 WMMA is the dequantise PATH, not its
frequency. Per weight: a strided global read of the packed word, shift
and mask, two f16->f32 converts for scale and bias, an fma, an
f32->f16 convert, a shared-memory store. Eight operations to produce
one half that the tensor core eats in a fraction of a cycle.

Marlin avoids all of it: bit tricks that emit f16 pairs straight from
the packed word (mask, OR with a magic exponent, subtract), written to
REGISTERS in fragment order rather than through shared memory. The
offline permutation is what makes the register write possible.

**So stage 2 is not an optimisation of stage 1 -- it is where the win
lives.** Stage 1 alone is 35% over FMA, under the 8 TFLOPS gate, and
not worth shipping. The kernel stays in the tree unwired, behind no
flag, as the starting point for stage 2.

### Stage 2 — offline permutation, raw mma.sync (1 week)

Replace WMMA with the raw instruction and remove the shuffles by
permuting the weights at compile time.

- `emit.rs` writes weights in `mma.sync` fragment order
- `FORMAT_VERSION` bump; the runtime refuses an old artifact rather than
  reading it wrongly
- `zeru show` reports the layout so a mismatch is visible
- expected 10-12 -> ~25 TFLOPS

Risk: this is the step that silently corrupts output if the permutation
is wrong. Mitigation: Stage 0's reference comparison, plus the existing
`all N sequences IDENTICAL` check at batch.

### Stage 3 — cp.async double buffering (1 week)

Stream the next tile while the current one computes.

- expected ~25 -> 40+ TFLOPS

### Stage 4 — tile tuning per model shape (ongoing)

- expected to approach 69, which is where vLLM sits

## Stop conditions

- Stage 1 under 8 TFLOPS: the approach is wrong for our shapes, stop and
  reassess rather than continuing to Stage 2.
- Any stage that fails the Stage 0 harness: revert, do not tune.
- Any stage that regresses batch 1: keep both kernels and select on M.

## What this does not touch

Cold start (0.26 s vs 17.7 s), install footprint (1.2 MB vs 9.4 GB) and
batch-1 throughput are unaffected by any of this. They are architectural
and already ahead.

## Separate, cheaper work

Batch 1 loses 1.8x to vLLM and it is latency, not arithmetic: 24 kernel
launches per layer x 32 layers = 768 per token, against 2.8 GB of weight
traffic that should take 1.4 ms but takes 8.8 ms. Fusing launches is
days, not weeks, and helps the single-user case that fast cold start is
already aimed at. It does not conflict with any stage above.

---

## The answer was not to write the kernel at all

Stage 1 failed at 3.05 TFLOPS. Three alternatives were measured instead
of assumed, and one of them is 8.78x.

### Dequantise once per layer, then cuBLAS

A weight is unpacked once per LAYER per STEP rather than once per
SEQUENCE, and the matmul runs on NVIDIA's tensor-core GEMM instead of
our CUDA-core FMA. Measured on the Mistral-7B FFN shape:

| batch | FMA (current) | deq + cuBLAS | gain |
|---:|---:|---:|---:|
| 32 | 1.665 ms / 2.26 TF | 0.190 ms / 19.82 TF | **8.78x** |
| 64 | 3.310 ms / 2.27 TF | 0.191 ms / 39.44 TF | **17.37x** |

max relative difference 0.0114, zero elements over 2%, both batches.

The shape of it matters more than the ratio: **our cost doubles from
batch 32 to 64 and the new path does not move at all.** The dequantise
is per layer per step, so it is flat in batch where ours is linear. The
advantage grows exactly where we were losing.

cuBLAS reached 90.62 TFLOPS at batch 64. vLLM measured 69 end to end.
The matmul is no longer what we lose on.

### The dequantise kernel shape is most of the win

| version | time | bandwidth |
|---|---:|---:|
| one thread per weight | 0.413 ms | 356 GB/s (18%) |
| **one thread per packed word** | **0.103 ms** | **1419 GB/s (73%)** |
| four words per thread | 0.207 ms | 711 GB/s (37%) |

One thread per weight had eight threads hitting the same packed word,
each re-reading scale and bias and each writing 2 bytes. One thread per
word reads each of those once and writes 8 halves as a single 16-byte
store.

Four words per thread was SLOWER than one: it recomputed row and group
indices four times and the compiler could not keep the uint4 in
registers. More work per thread is not automatically better.

### Why this beats writing our own kernel

  our FMA kernel          2.26 TFLOPS
  our WMMA attempt        3.05
  a plain fp16 WMMA probe 12.29
  cuBLAS                  45.96

Every hand-written version loses to cuBLAS by a wide margin. Stage 2's
weight permutation would be worth doing only to beat 45.96, which is
not where we are.

### Cost

A scratch buffer of one layer's weights in f16 -- 117 MB for
Mistral-7B, reused across layers. Pays above batch ~16; below that the
0.103 ms dominates and the current kernel is better. One branch.

---

## Sub-4-bit: measured, and it does not pay

The GPU-memory moat over vLLM is 11% (5813 MiB against a measured
6553), and both engines are dominated by the same int4 weights. Going
below 4 bits is the only lever that moves that number much, and we own
the compiler, so it looked like the obvious next step.

Simulated on the real affine scheme -- f16 scale and bias per group,
round-to-nearest, the same arithmetic quant.rs performs -- relative RMS
error per group against 7B artifact size:

| bits | group | rel RMS | 7B size |
|---:|---:|---:|---:|
| 4 | 64 | 0.0894 | 3.94 GB  (current) |
| 4 | 32 | 0.0781 | 4.38 GB |
| 4 | 128 | 0.0999 | 3.72 GB |
| 3 | 16 | 0.1390 | 4.38 GB |
| 3 | 32 | 0.1677 | 3.50 GB |
| 3 | 64 | 0.1916 | 3.06 GB |
| 2 | 16 | 0.3266 | 3.50 GB |
| 2 | 32 | 0.3918 | 2.62 GB |

3-bit costs 2.1x the error to save 22% of the weights. 3-bit at group
32 still costs 1.9x to save 11%. 2-bit is 5x the error. Error rises
with bit depth faster than size falls, at every group size tried.

So the format is not where the memory moat comes from, and
`quant.rs`'s refusal to emit anything but 4 bits stays. The honest
statement of the moat is install footprint (1.5 MB against 9.6 GB) and
cold start (0.26 s against 17.7 s), both architectural; GPU residency
is 11% and will stay roughly there.

What remains on GPU memory, after the 160 MB cut in 058df5e:

| component | MiB | note |
|---|---:|---|
| CUDA context | 1033 | both engines pay it |
| int4 weights | 4066 | irreducible, per above |
| KV @ 2048 ctx | 273 | scales with batch |
| cuBLAS scratch | 304 | ~112 possible if q/k/v/o share safely |
| other | 137 | |

Only the scratch line is still movable, and it is worth ~190 MB.

## Attention is not the next target, and cuBLAS cannot do it anyway

Checked before building. Two reasons it is the wrong move:

1. `paged_attention_batch` is a flash-style online-softmax kernel
   reading K/V out of a paged cache. cuBLAS has no paged gather, which
   is why vLLM uses FlashAttention here and not cuBLAS either. "Put
   attention on cuBLAS" is not a thing that can be done.

2. At the context our benchmarks actually run, attention is
   negligible. Per decode step on a Mistral-7B:

   | | bytes/step | at 1935 GB/s |
   |---|---:|---:|
   | weights | 4.07 GB | 2.10 ms |
   | KV, ctx 2048 batch 32 | 8.59 GB | 4.44 ms |
   | KV, ctx 64 batch 32 | 0.27 GB | 0.14 ms |

   Our benchmarks use a 6-token prompt, so attention is ~3% of the
   traffic and the measured 0.19-0.30x gap against vLLM is essentially
   all matmul.

This matters for how the gap is reported: at LONG context the ranking
would change, because attention becomes the larger stream for both
engines and ours is a reasonable flash-style kernel. Nobody has
measured either engine atlong context yet. That is a cheap experiment
and worth doing before more kernel work.

### Measured: long context does not rescue us

The hope was that at long context attention dominates for both
engines, where ours is a reasonable flash-style kernel, so the ranking
might change. Measured on Mistral-7B, A100, step time in us:

| ctx | batch 8 | batch 32 | attention share, b32 |
|---:|---:|---:|---:|
| 16 | 25719 | 28365 | 0% |
| 128 | 26403 | 29218 | 2.9% |
| 512 | 26984 | 33126 | 14.4% |
| 1024 | 28769 | 38497 | 26.3% |

Attention's slope is 3.0 us/token at batch 8 and 10.1 at batch 32.
Real, but it grows ON TOP OF a matmul intercept that does not move:
28.4 ms of a 38.5 ms step at batch 32 and ctx 1024, and 25.7 of 28.8
at batch 8.

So attention never becomes the thing we lose on -- it is added to the
thing we already lose on. Three independent measurements now point at
the matmul: the batch sweep, the retile failures, and this.

## Batch 1 is TWO problems, and neither is the matmul

At batch 1 the activation is one row, so the matmul argument that
explains batch 8-64 does not apply at all. Measured step time against
model size, batch 1, A100:

| model | weights | step | implied GB/s |
|---|---:|---:|---:|
| llama | 681 MB | 2937 us | 243 |
| phi3 | 2186 MB | 6786 us | 337 |
| mistral | 4066 MB | 9322 us | 457 |

A linear fit gives `step_us = 2040 + 1.864 * MB`, which separates two
independent costs:

**1. 2.04 ms fixed per step, independent of model size.** On the
681 MB llama that is 69% of the whole step; on the 7B it is 22%. This
is the 24 launches per layer x 32 layers. CUDA graphs already help
(354 vs 313 tok/s on the llama), so the cost is not the launch API --
it is that the kernels are too many and each too small to fill the
GPU. Fusing them is the fix and it is days, not weeks.

**2. Marginal bandwidth of 562 GB/s against a measured 1935
roofline** -- 29%. The weight read itself runs 3.4x slower than the
hardware allows, even with the matmul removed from the question.

For comparison at batch 1: we reach 24% of the memory roofline, vLLM
reaches 45%. Both are far from the 476 tok/s a perfect weight read
would give, which is why batch 1 is the closest ratio (0.54x) despite
being the case we most want to win.

So the work splits cleanly:
- batch 1-7: fuse launches (problem 1), then chase the 562 GB/s
- batch 8+: the matmul, 2.26 vs 45.96 TFLOPS

These are different fixes. Treating them as one problem is what sent
the last several measurements in the wrong direction.

## The exact number, measured with dmon

Six kernel variants produced no gain at batch 1, which was the signal
that the bottleneck was not where I kept looking. `nvidia-smi dmon`
settles it:

| path | SM | memory | batch-1 tok/s |
|---|---:|---:|---:|
| our FMA kernel | 100% | 28% | 122 |
| cuBLAS | 100% | 76% | 42 |

**We are compute-bound, not memory-bound.** The "562 GB/s against a
1935 roofline" framing in the earlier sections is wrong: memory is 72%
idle. The SMs are saturated unpacking nibbles.

Per 8 weights `q4_dot8_off` issues ~8 shifts, 8 int-to-float converts,
16 FMA and 8 adds -- roughly three times the arithmetic of the dot
product it serves. At batch 1 the model does 14.2 GFLOP of useful work
per token but the SMs retire closer to 4.8 TFLOPS of instructions in
8.95 ms.

What this rules out, each measured on the real path:

| attempt | result |
|---|---|
| uint4 weight loads | 8732 vs 8738 us |
| rows per thread (tiled GEMM) | 0.6x |
| rows per warp (warprow GEMM) | 1.00x |
| rows per warp (matvec) | 121.9 vs 122.2 |
| half2 unpack arithmetic | 122.2 vs 122.2 |
| q/k/v launch fusion | 1.04x (the only gain) |

Every memory-shaped fix failed because memory was never the limit.
Even the half2 version failed, which says the limit is not raw
instruction count either -- it is that the unpack sits in the
dependency chain between the load and the FMA.

That is exactly what Marlin's bit trick removes: it emits f16 pairs
straight from the packed word with a mask, an OR against a magic
exponent, and a subtract -- no int-to-float conversion, no separate
scale multiply in the chain.

So the remaining options are honest and narrow:

- **batch >= 8: cuBLAS, already shipping.** It is 100% SM and 76%
  memory, and it wins because the activation rows amortise the scratch
  round-trip.
- **batch 1-7: the unpack dependency chain.** Marlin-style bit tricks
  in the existing FMA kernel, no tensor cores needed. This is the one
  thing not yet tried, and it is the only lever the measurements leave.

## The cuBLAS FFN bug: isolated to group size, not yet fixed

Found by deepening parity from 7 tokens to 40. phi3 and qwen2 diverge
at token 23 from batch 6 up -- the batch at which cuBLAS engages.
`ZERU_NO_CUBLAS_FFN=1` fixes both, so the fault is in the FFN cuBLAS
path, which predates this session.

It is a real fault, not float tolerance: `all N sequences IDENTICAL`
also fails, and sequences that share a prompt under greedy decoding
cannot legitimately differ from each other.

The decisive isolation is the same model at two group sizes:

| artifact | group | 40-token parity |
|---|---:|---|
| qwen2 bd2110 | 32 | FAILS |
| qwen2 ff1942 | 64 | passes |
| qwen2 87fd7e | 64 | passes |

Same architecture, same shapes, same everything but the quantisation
group. So the fault is in how the dequantise path handles group 32.

phi3 is group 64 and still fails, so group size cannot be the whole
story. Its distinguishing feature among the dense models is
d_model 3072 -- every passing model is 4096 or 896.

Two hypotheses were tried and measured, and BOTH were no-ops:

- `e_rows` instead of the shape's `ffn_dim` for the GEMM dimensions
- `d_rows` instead of `dm` for the down projection

A dimension dump proved why: on all three models ffn == e_rows and
d_rows == dm exactly. They never disagreed. Reverted.

What is actually known:
- the FFN cuBLAS path, not qkv, o_proj or the head
- from batch 6 (cublas_min) up, deterministic
- group 32 fails where group 64 passes on the same model
- phi3 fails at group 64, so there is a second factor

### Further narrowing, all measured

Ruled out since:

- **Dequantise group indexing.** `g = row*(cols/group) + (wi*8)/group`
  was checked by hand against all four models' shapes; the last word
  of a row maps to the last group in every case (mistral 63/63, phi3
  47/47, qwen2-g32 27/27, qwen2-g64 13/13). The indexing is right.

- **Header group vs real group.** Derived the true group from
  `scales_len / 2 / rows` and compared against the header on every
  model. They agree everywhere: phi3 64, qwen2-g32 32, qwen2-g64 64,
  mistral 64. No mismatch to exploit.

- **Buffer aliasing on `sg`.** `down` is unpacked into gate's buffer
  to save 112 MB, which makes sg a write-after-read within a layer.
  Tested with a dedicated buffer behind ZERU_SEP_DOWN: phi3 and
  qwen2-g32 both still diverge, identically. Not the cause, and the
  memory saving is therefore safe to keep.

- **`e_rows` / `d_rows` vs the shape.** Dumped: ffn == e_rows and
  d_rows == dm on every model. They never disagree.

Still unexplained. What remains untested is the activation path --
`ffn_act_mul` and `widen_f16_f32` -- and the possibility that this is
a cuBLAS numerical difference that only shows on these two shapes
rather than a logic error. The next step is to dump `gq` after the
gate GEMM for a failing and a passing model and compare against the
FMA kernel's output elementwise, rather than inferring from tokens.

## Metal is 5-10% of roofline, measured

Local M5, 16 GB unified memory. 128-token runs with warmup discarded,
since short runs on this backend are almost entirely warmup -- a
16-token run reported 83 tok/s for a model that sustains 55.

| model | weights | batch 1 | batch 8 |
|---|---:|---:|---:|
| llama 1B | 17 MB | 1139-1291 | 2162-2490 |
| qwen2 0.5B | 281 MB | 54.5 | 108 |
| gemma2 | 1478 MB | 12.8 | 19.8 |
| olmoe MoE | 3893 MB | 21.9 | 43.6 |

gemma2 at 12.8 tok/s against 1478 MB of weights is **18.5 GB/s
effective**. An M5's unified memory does hundreds of GB/s, so this is
roughly 5-10% of roofline; the same model should sustain ~140 tok/s.

The GPU reads 93% utilisation during the run, so it is busy rather
than stalled -- the same signature the CUDA backend showed before the
cuBLAS work, and the same cause: scalar kernels.

`grep -rn simdgroup_matrix zeru-metal/` returns nothing. Apple Silicon
exposes matrix units through `simdgroup_matrix` in MSL, which is the
direct counterpart to what cuBLAS reaches on NVIDIA. Every matmul here
is a hand-written scalar kernel, and the dequantise-once-then-GEMM
path that took CUDA from 278 to 1864 tok/s at batch 64 today is not
wired on Metal at all.

Batch 8 gives only 1.6-2x over batch 1 here, against 2.6x on CUDA,
which is the same lack of weight reuse showing up a second way.

So the Metal work is the CUDA work over again, with `simdgroup_matrix`
in place of cuBLAS. The diagnosis is already done; only the kernel is
missing.

## The Metal target: llama.cpp, measured on the same machine

llama.cpp b12845 on this M5, a 4.92 GiB Q4_K_M model, `llama-bench
-n 64`:

```
gemma4 E4B Q4_K_M   4.92 GiB   7.46B   MTL,BLAS   tg64   35.45 ± 0.08 t/s
```

Normalised against our own run, since the models differ in size:

| engine | weights | tok/s | effective GB/s |
|---|---:|---:|---:|
| llama.cpp | 4.92 GiB | 35.45 | **174.4** |
| zeru (gemma2) | 1.44 GiB | 12.8 | **18.4** |

**9.5x behind per byte moved.** At llama.cpp's efficiency our gemma2
would sustain ~121 tok/s instead of 12.8.

Note `MTL,BLAS` in their backend column: llama.cpp reaches Apple's
Accelerate/BLAS and the matrix units. We reach neither.

The cause is the same shape the CUDA backend had. Our dispatch is
`(n_rows, 1, 1)` threadgroups -- one row per threadgroup -- and the
inner loop is a 4-byte `uint` load per thread with scalar unpacking.
That is the kernel that measured ~150 GB/s on an A100 against a 1935
GB/s roofline, and it measures 18.4 GB/s here.

So the Metal plan is the CUDA plan with `simdgroup_matrix` in place of
cuBLAS:

1. dequantise a layer's weights once per step into f16 scratch
2. `simdgroup_matrix` GEMM over that scratch
3. gate it on batch size, measured, as cublas_min was

Steps 1 and 3 are already written and proven on CUDA. Only step 2 is
new, and the kernel is small -- Apple's `simdgroup_multiply_accumulate`
takes 8x8 fragments, so it is the same loop structure as the WMMA
attempt in Stage 1 above, without the dequantise-in-the-inner-loop
mistake that made that attempt slow.

## Metal batch 1: measured against ollama, and two fixes that did nothing

Three engines on gemma2-2b, this M5, batch 1, same prompt:

| engine | file | tok/s | RAM | GB/s |
|---|---:|---:|---:|---:|
| ollama | 1.6 GB Q4_0 | 69.3 | 2151 MB | 112 |
| llama.cpp (ollama's own blob) | 1.51 GiB | 66.3 | - | 107 |
| zeru | 1.48 GB int4 | 36.7 | **158 MB** | 54 |

llama.cpp was pointed at ollama's blob, so those two read byte-identical
weights; 69 vs 66 is the server overhead.

So: **1.9x slower, 13.6x less resident memory.** Per MB of RAM we get
7.2x their throughput, which is the honest statement of the trade --
we mmap and let the OS page, they load resident and pay for it.

The gap is bandwidth, not arithmetic and not dispatch count:

- speed tracks WEIGHTS, not layers. qwen2 (24 layers, 0.28 GB) does
  176 tok/s; gemma2 (26 layers, 1.48 GB) does 37. Weight ratio 5.3x,
  speed ratio 4.8x. A dispatch-bound engine would track layer count.
- ollama at 112 GB/s is near this chip's roofline. We are at 54.

Two fixes tried, both measured, both no-ops:

1. **Multi-row matvec** (`q4_matvec_rows`, 8 rows per threadgroup, one
   simdgroup each). 37.0 -> 37.2. The reason it cannot help: the
   existing kernel already dispatches `BEST_THREADS_PER_GROUP = 32`,
   exactly one simdgroup per row, so packing eight of them into one
   threadgroup issues the same loads. I should have read that constant
   before writing the kernel.

2. **Hoisting the scale/bias loads** out of the inner loop, so the two
   scalar reads happen once per uint4 instead of four times. 37.0 ->
   36.4. Slightly worse.

What is still untested, and is the remaining structural difference:
ollama's Q4_0 packs 32 weights and their f16 scale **contiguously in
one block**, so the GPU reads one coherent stream. Ours keeps weights,
scales and biases in three separate arrays at different offsets --
three streams per row. Testing that means changing the artifact
layout in the compiler, not the kernel.

### The layout change: built, correct, and SLOWER on the real model

Implemented end to end -- emit.rs writes the interleaved blocks,
FORMAT_VERSION 4, and every kernel that reads quantised weights was
converted: q4_matvec_batch, q4_dequantise_mtl, moe_gate_up_batch,
moe_down_batch, embed_lookup_batch.

qwen2-0.5B produced byte-identical tokens, so the implementation was
right. Then:

  v3 (three streams)  153.2  173.4  173.1 tok/s
  v4 (one stream)     152.7  158.2  158.7 tok/s

**Slower**, by about 9%. And olmoe in v4 produced a single token at
0.9 tok/s, so the MoE conversion also has a bug.

The microbenchmark measured 2.6x on this exact change (37.1 -> 96.5
GB/s). It did not transfer. The difference between the two settings:

- the microbenchmark read ONE matrix repeatedly, 170 MB, nothing else
  competing for cache or bandwidth
- the real step interleaves norms, attention, KV reads and sampling
  between the matmuls, and reads each weight exactly once

So the microbenchmark measured a cache-residency effect that does not
exist in a real decode step, where every weight is a compulsory miss
regardless of layout. Interleaving scale and bias with the weights
adds 12.5% to the bytes that must be read, and at batch 1 that cost
is real while the locality gain is not.

Reverted. v3 stands.

What this rules out: the layout is not why we read at 54 GB/s against
ollama's 112. The remaining candidates are the ones not yet measured
-- how llama.cpp schedules its dispatches, and whether it keeps
weights in a different residency class than our mmap.

## Found it: the kernel is fine, the dispatch overhead is not

Ran the diagnostic from the review -- isolate a single matvec outside
the graph on a cold buffer:

  604 MB of weights, 524288 x 2304, group 64
    our kernel, standalone   6.072 ms   111.9 GB/s
    inside the engine                    55.0 GB/s

**Same kernel, half the throughput.** Standalone it matches ollama's
112 GB/s exactly. So every kernel-level theory was wrong, and the
measurements that rejected them were right: the arithmetic, the row
blocking, the layout and the unpack were never the problem.

The arithmetic on gemma2-2b:

  step at 36 tok/s                     27.5 ms
  1.48 GB at 111.9 GB/s                13.2 ms
  overhead                             14.3 ms  -- 52% of the step

Roughly 46us per dispatch over ~312 dispatches per token.

Also checked, and not the cause:
- **Alignment.** The weights section lands at byte 3293184: 64-, 128-
  and page-aligned. emit.rs already pads every tensor to 64.
- **Occupancy.** Both kernels report maxTotalThreadsPerThreadgroup
  1024, so there is no register pressure, and sweeping 1 to 16
  simdgroups per threadgroup moves nothing (36.0 down to 35.6).
- **Command buffer count.** Already one per step, not one per
  dispatch.

So the fix is to issue fewer, larger dispatches. The FFN alone is
three per layer (gate, up, down) plus an activation; qkv is three
more. Fusing qkv into one dispatch and gate+up into one would cut
~100 of the 312.

## It is attention, not the matmuls

The review was right that the gap is entirely between the matvecs.
Stubbing out each class of dispatch and timing the step located it in
one run -- gemma2-2b, batch 1, output garbage, timing only:

  skipped            tok/s   ms/step
  nothing             36.2      27.6
  norms               39.4      25.4
  rope + kv write     40.4      24.8
  **attention**       57.8      17.3
  all three           60.3      16.6

**Attention is 10.3 ms of a 27.6 ms step.** The matmuls, which I spent
the day optimising, were never the problem -- the real FFN shape
already reads at 112.5 GB/s standalone, matching ollama.

The cause is parallelism, not arithmetic. Metal dispatches attention
as `(batch, n_heads, 1)`, so a batch-1 Gemma-2 with 8 heads launches
**8 threadgroups on a 10-core GPU** and each one scans the entire KV
cache serially.

The CUDA backend already solves this: there `paged_attention_batch`
dispatches `(n_heads, n_chunks, batch)` and `attention_merge` combines
the per-chunk partials, so the KV scan is split across threadgroups.
`grep attention_merge zeru-metal/` returns nothing -- the Metal
backend never got that axis.

So the fix is to port the chunked attention the CUDA side already has.
Eight chunks would take 8 threadgroups to 64, which is the first time
today a change has a measured 10 ms to aim at rather than a theory.

### What llama.cpp's attention does differently

Read `fa_vec_common.metal`, `kernel_flash_attn_ext_vec`.

Their output accumulator is declared:

```
o4_t lo[Q][DV4/NL];      // NL = NW/NE, lanes per head-dim slice
```

`DV4` is head_dim/4 and `NL` divides it further, so each THREAD holds
only head_dim/NL values. At DV=128 and NL=4 that is 32 floats per
thread.

Ours is:

```
float acc[ATTN_MAX_HEAD_DIM];   // 256
```

Every thread holds the ENTIRE head_dim. 1 KB of accumulator per
thread against their 128 bytes.

The reduction differs the same way. Ours builds
`sh_acc[8][ATTN_MAX_HEAD_DIM]` -- 8 KB of threadgroup memory -- to
combine partial results across threads. Theirs reduces across lanes
within a simdgroup and needs no shared array for the accumulator at
all.

This is why the occupancy check was misleading: the pipeline reports
maxTotalThreadsPerThreadgroup 1024, so nothing is spilling, but how
many THREADGROUPS can be resident per core is set by registers and
threadgroup memory per group, and ours uses roughly 8x more of both.

So the fix is to split head_dim across lanes rather than giving every
thread the whole vector. That is a rewrite of the accumulator and the
reduction, not a parameter change, and it is the first Metal finding
today that explains the 10.3 ms rather than guessing at it.
