# What llama.cpp does, read end to end

Measured gaps first, so the rest is weighed against something:

| | zeru | llama.cpp | ratio |
|---|---:|---:|---:|
| Metal, gemma2-2b | 47.9 tok/s | 69.3 | 1.45x |
| CPU ARM, qwen2-0.5B | 72 | — | — |
| CPU x86, qwen2-0.5B | 4.0 | 26.6 | **6.7x** |

x86 is the worst and the reason is known: we have a NEON path and no
AVX2 one, so Linux and Windows run plain scalar Rust.

## 1. Weight layout: one contiguous block, not three arrays

```c
#define QK4_0 32
typedef struct {
    ggml_half d;            // scale
    uint8_t qs[QK4_0 / 2];  // 16 bytes of nibbles
} block_q4_0;               // 18 bytes, contiguous
```

Scale and quants sit together. Reading a row is one stream.

Ours splits a tensor into `data_offset`, `scales_offset`,
`biases_offset` -- three regions, three streams per row.

I tested interleaving this earlier (commit c9f8030, reverted): a
microbenchmark said 2.6x, the real engine measured 9% SLOWER. The
microbenchmark read one matrix repeatedly and was measuring cache
residency that a decode step never sees. So the layout is **not**
where their advantage comes from, which the measurement settles.

Worth keeping: they are symmetric (`(n-8)*d`) where we are affine
(`n*s + b`). Affine costs an extra f16 per group and an extra term in
the dot product, and buys accuracy on distributions that are not
centred. That is a real trade we chose deliberately.

## 2. Activations are quantised to int8, always

`ggml_vec_dot_q4_0_q8_0` -- the name says it. The weights are q4_0 and
the **activation is q8_0**, quantised once per row-block before the
matmul. Then the whole dot product is integer:

```c
__m256i qx = bytes_from_nibbles_32(x[ib].qs);
qx = _mm256_sub_epi8(qx, _mm256_set1_epi8(8));   // to [-8, +7]
acc = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float(qx, qy), acc);
```

One `_mm256_fmadd_ps` per 32 weights, with the scale applied once per
block rather than per element.

We have this on ARM behind `ZERU_CPU_INT8` and it measured 1.18x. It
is off by default because int8 activations change the output enough to
flip an argmax, and the float path matches the GPU backends exactly.
**They accept that divergence and we do not** -- which is a product
decision, not a technical one, and worth revisiting.

## 3. Repacking: four rows interleaved at load

`repack.cpp` builds `block_q4_0x4` and `block_q4_0x8`: four or eight
rows' worth of blocks interleaved so one SIMD load feeds four or eight
output rows at once. The deltas go first, then the quants in
interleaved chunks.

This is the piece we have nothing like. Our matvec reads one row at a
time; theirs reads four rows per load. On a matvec -- one activation,
many rows -- that is a 4x reduction in load instructions for the same
arithmetic.

This is almost certainly the largest single difference on CPU.

## 4. Threading: chunked work-stealing, not a fixed split

```c
atomic_store_explicit(&params->threadpool->current_chunk, nth, ...);
if (nchunk0 * nchunk1 < nth * 4 || ggml_is_numa()) {
    nchunk0 = nr0 > nr1 ? nth : 1;   // parallelise by src0 rows
}
```

Threads pull chunks off an atomic counter rather than being handed a
fixed slice. Ours splits rows evenly up front, so one slow core
stalls the whole matvec.

We did fix the bigger half of this already: a persistent pool instead
of spawning per matvec, worth 1.25x (commit 8a57e1d).

## 5. Metal: the one place we already copied them

`kernel_flash_attn_ext_vec` declares `o4_t lo[Q][DV4/NL]` -- head_dim
split across lanes. Ours had `float acc[ATTN_MAX_HEAD_DIM]`, the whole
vector per thread.

Ported in commit 563dffa: gemma2 36.4 -> 47.9 tok/s. That is the only
change today that moved a number materially, and it came from reading
their source rather than guessing.

Their matvec also uses NR0=4 rows per simdgroup with the activation
cached in registers. Ported, worth 3%.

## What this says to do, in order

1. **AVX2 `q4_dot`** -- mirrors the NEON path that already works.
   x86 is at 6.7x and is the only platform with no SIMD at all.
   Biggest gap, smallest work.

2. **Row-interleaved repack** -- four rows per load, the thing in
   section 3 we have no equivalent of. Larger change: it touches the
   artifact layout or needs a load-time repack step.

3. **Decide on int8 activations** -- already written, measured 1.18x,
   held back by a correctness standard they do not hold. If exact
   cross-backend agreement is not worth 18%, turn it on.

4. **Work-stealing chunks** -- smallest of the four.

What this says NOT to do: the contiguous block layout. It was tried,
measured, and reverted, and section 1 explains why the microbenchmark
that suggested it was lying.
