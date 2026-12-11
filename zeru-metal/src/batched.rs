//! Batched Metal kernels: one threadgroup per sequence.
//!
//! The single-token kernels in `decode.rs`, `model.rs` and `matmul.rs`
//! each serve one sequence. Serving many concurrent requests means
//! either running those once per sequence -- which multiplies an
//! already launch-bound workload by the batch width -- or giving every
//! kernel a sequence dimension. These are the latter.
//!
//! The convention throughout: `batch` is the number of live sequences,
//! activations are `[batch][d]` row-major, and the grid's x (or y, where
//! x indexes rows) is the sequence. A kernel that cannot find work for
//! its sequence returns rather than clamping, because a clamped index
//! silently computes another sequence's answer.
//!
//! These mirror `zeru-cuda/kernels/offset.cu`'s `*_batch` kernels
//! semantically, including `offset_one` on every norm: the Gemma
//! convention has to survive batching, and a norm that quietly drops it
//! is the kind of divergence that only shows up on one model family.

pub const BATCHED_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Shared by every batched norm. `offset_one` selects Gemma's (1 + w)
// weight convention; see rmsnorm_off1 in decode.rs.
inline float norm_weight(half w, uint offset_one)
{
    return offset_one ? (1.0f + float(w)) : float(w);
}

// RMSNorm over a batch: one threadgroup per sequence.
kernel void rmsnorm_batch(device const half* x        [[buffer(0)]],
                          device const uchar* weights [[buffer(1)]],
                          device half* out            [[buffer(2)]],
                          constant ulong& w_off       [[buffer(3)]],
                          constant uint& d            [[buffer(4)]],
                          constant float& eps         [[buffer(5)]],
                          constant uint& batch        [[buffer(6)]],
                          constant uint& offset_one   [[buffer(7)]],
                          uint3 gid  [[threadgroup_position_in_grid]],
                          uint3 tid3 [[thread_position_in_threadgroup]],
                          uint3 tpg  [[threads_per_threadgroup]],
                          uint lane  [[thread_index_in_simdgroup]],
                          uint sgid  [[simdgroup_index_in_threadgroup]])
{
    const uint seq = gid.x;
    if (seq >= batch) return;
    device const half* weight = (device const half*)(weights + w_off);
    device const half* xs = x + (ulong)seq * d;
    device half* os = out + (ulong)seq * d;
    const uint tid = tid3.x, n = tpg.x;

    float sum = 0.0f;
    for (uint i = tid; i < d; i += n) {
        const float v = float(xs[i]);
        sum += v * v;
    }
    sum = simd_sum(sum);
    threadgroup float partial[32];
    threadgroup float scale_sh;
    if (lane == 0) partial[sgid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        const uint nsg = (n + 31) / 32;
        for (uint i = 0; i < nsg; ++i) t += partial[i];
        scale_sh = rsqrt(t / float(d) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = scale_sh;
    for (uint i = tid; i < d; i += n) {
        os[i] = half(float(xs[i]) * sc * norm_weight(weight[i], offset_one));
    }
}

// Residual add fused with the norm of the result, per sequence.
// `residual += src`, then `out = norm(residual)`.
kernel void accum_rmsnorm_batch(device half* residual      [[buffer(0)]],
                                // f32: the projection that feeds this
                                // is written f32, and rounding it to
                                // half first loses ~1e-6 a layer.
                                device const float* src    [[buffer(1)]],
                                device const uchar* weights[[buffer(2)]],
                                device half* out           [[buffer(3)]],
                                constant ulong& w_off      [[buffer(4)]],
                                constant uint& d           [[buffer(5)]],
                                constant float& eps        [[buffer(6)]],
                                constant uint& batch       [[buffer(7)]],
                                constant uint& offset_one  [[buffer(8)]],
                                uint3 gid  [[threadgroup_position_in_grid]],
                                uint3 tid3 [[thread_position_in_threadgroup]],
                                uint3 tpg  [[threads_per_threadgroup]],
                                uint lane  [[thread_index_in_simdgroup]],
                                uint sgid  [[simdgroup_index_in_threadgroup]])
{
    const uint seq = gid.x;
    if (seq >= batch) return;
    device const half* weight = (device const half*)(weights + w_off);
    device half* rs = residual + (ulong)seq * d;
    device const float* ss = src + (ulong)seq * d;
    device half* os = out + (ulong)seq * d;
    const uint tid = tid3.x, n = tpg.x;

    // Write the residual as half FIRST, then read it back for the sum.
    //
    // Keeping `v` in f32 for the sum is more accurate and does not
    // match: `run` stores the residual (accum_scaled) and norms it in a
    // separate kernel, so its sum sees the ROUNDED value. The
    // difference is ~1e-6 per layer, invisible at layer 0 and enough,
    // over sixteen, to flip an argmax between two close logits. The
    // fused kernel has to round where the unfused pair rounds.
    float sum = 0.0f;
    for (uint i = tid; i < d; i += n) {
        rs[i] = half(float(rs[i]) + ss[i]);
        const float v = float(rs[i]);
        sum += v * v;
    }
    sum = simd_sum(sum);
    threadgroup float partial[32];
    threadgroup float scale_sh;
    if (lane == 0) partial[sgid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        const uint nsg = (n + 31) / 32;
        for (uint i = 0; i < nsg; ++i) t += partial[i];
        scale_sh = rsqrt(t / float(d) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = scale_sh;
    for (uint i = tid; i < d; i += n) {
        os[i] = half(float(rs[i]) * sc * norm_weight(weight[i], offset_one));
    }
}

// Residual accumulate across a batch: residual += w * src.
//
// Separate from the norm that follows it, matching `run`. Fusing the
// two is faster and does NOT give the same answer: fused, each thread
// sums the value it just computed; unfused, the norm re-reads a
// residual that has been through half. The difference is one ULP of
// f16 per element, which is nothing at one layer and moved the argmax
// by layer sixteen.
kernel void accum_scaled_batch(device half* dst        [[buffer(0)]],
                               device const float* src [[buffer(1)]],
                               constant float& w       [[buffer(2)]],
                               constant uint& n        [[buffer(3)]],
                               constant uint& batch    [[buffer(4)]],
                               uint3 gid [[thread_position_in_grid]])
{
    const uint i = gid.x, seq = gid.y;
    if (i >= n || seq >= batch) return;
    const ulong o = (ulong)seq * n + i;
    dst[o] = half(float(dst[o]) + w * src[o]);
}

// Gemma's sandwich norm across a batch: norm `src`, add into residual.
kernel void norm_then_accum_batch(device half* residual      [[buffer(0)]],
                                  device const float* src    [[buffer(1)]],
                                  device const uchar* weights[[buffer(2)]],
                                  constant ulong& w_off      [[buffer(3)]],
                                  constant uint& d           [[buffer(4)]],
                                  constant float& eps        [[buffer(5)]],
                                  constant uint& batch       [[buffer(6)]],
                                  constant uint& offset_one  [[buffer(7)]],
                                  uint3 gid  [[threadgroup_position_in_grid]],
                                  uint3 tid3 [[thread_position_in_threadgroup]],
                                  uint3 tpg  [[threads_per_threadgroup]],
                                  uint lane  [[thread_index_in_simdgroup]],
                                  uint sgid  [[simdgroup_index_in_threadgroup]])
{
    const uint seq = gid.x;
    if (seq >= batch) return;
    device const half* weight = (device const half*)(weights + w_off);
    device half* rs = residual + (ulong)seq * d;
    device const float* ss = src + (ulong)seq * d;
    const uint tid = tid3.x, n = tpg.x;

    float sum = 0.0f;
    for (uint i = tid; i < d; i += n) {
        const float v = ss[i];
        sum += v * v;
    }
    sum = simd_sum(sum);
    threadgroup float partial[32];
    threadgroup float scale_sh;
    if (lane == 0) partial[sgid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        const uint nsg = (n + 31) / 32;
        for (uint i = 0; i < nsg; ++i) t += partial[i];
        scale_sh = rsqrt(t / float(d) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = scale_sh;
    for (uint i = tid; i < d; i += n) {
        rs[i] = half(float(rs[i]) + ss[i] * sc
                     * norm_weight(weight[i], offset_one));
    }
}

// Per-head RMSNorm across a batch.
//
// Qwen3 norms each attention head separately: the weight is `head_dim`
// long and applies to every head, so a 4096-element q projection is 32
// independent norms of 128. Normalising the whole projection with a
// 128-element weight reads past the weight and mixes every head's
// magnitude into one scale. Grid is (head, seq).
kernel void rmsnorm_heads_batch(device half* x              [[buffer(0)]],
                                device const uchar* weights [[buffer(1)]],
                                constant ulong& w_off       [[buffer(2)]],
                                constant uint& n_heads      [[buffer(3)]],
                                constant uint& head_dim     [[buffer(4)]],
                                constant float& eps         [[buffer(5)]],
                                constant uint& batch        [[buffer(6)]],
                                constant uint& offset_one   [[buffer(7)]],
                                uint3 gid  [[threadgroup_position_in_grid]],
                                uint3 tid3 [[thread_position_in_threadgroup]],
                                uint3 tpg  [[threads_per_threadgroup]],
                                uint lane  [[thread_index_in_simdgroup]],
                                uint sgid  [[simdgroup_index_in_threadgroup]])
{
    const uint head = gid.x, seq = gid.y;
    if (head >= n_heads || seq >= batch) return;
    device const half* weight = (device const half*)(weights + w_off);
    device half* h = x + ((ulong)seq * n_heads + head) * head_dim;
    const uint tid = tid3.x, n = tpg.x;

    float sum = 0.0f;
    for (uint i = tid; i < head_dim; i += n) {
        const float v = float(h[i]);
        sum += v * v;
    }
    sum = simd_sum(sum);
    threadgroup float partial[32];
    threadgroup float scale_sh;
    if (lane == 0) partial[sgid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        const uint nsg = (n + 31) / 32;
        for (uint i = 0; i < nsg; ++i) t += partial[i];
        scale_sh = rsqrt(t / float(head_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = scale_sh;
    for (uint i = tid; i < head_dim; i += n) {
        h[i] = half(float(h[i]) * sc * norm_weight(weight[i], offset_one));
    }
}

// Embedding lookup for a batch of token ids, 4-bit table.
kernel void embed_lookup_batch(device const uchar* weights [[buffer(0)]],
                               device half* out            [[buffer(1)]],
                               device const uint* toks     [[buffer(2)]],
                               constant ulong& w_off       [[buffer(3)]],
                               constant ulong& s_off       [[buffer(4)]],
                               constant ulong& b_off       [[buffer(5)]],
                               constant uint& d            [[buffer(6)]],
                               constant uint& group        [[buffer(7)]],
                               constant uint& batch        [[buffer(8)]],
                               uint3 gid [[thread_position_in_grid]])
{
    const uint i = gid.x, seq = gid.y;
    if (i >= d || seq >= batch) return;
    const uint row = toks[seq];
    device const uint* w = (device const uint*)(weights + w_off);
    device const half* s = (device const half*)(weights + s_off);
    device const half* b = (device const half*)(weights + b_off);

    const uint per_row = d / 8;
    const uint word = w[(ulong)row * per_row + i / 8];
    const uint nib = (word >> ((i % 8) * 4)) & 0xF;
    const uint gpr = d / group;
    const ulong si = (ulong)row * gpr + i / group;
    out[(ulong)seq * d + i] = half(float(nib) * float(s[si]) + float(b[si]));
}

// Embedding lookup for a batch, full-precision (untied) table.
kernel void embed_lookup_f16_batch(device const uchar* weights [[buffer(0)]],
                                   device half* out            [[buffer(1)]],
                                   device const uint* toks     [[buffer(2)]],
                                   constant ulong& w_off       [[buffer(3)]],
                                   constant uint& d            [[buffer(4)]],
                                   constant uint& batch        [[buffer(5)]],
                                   uint3 gid [[thread_position_in_grid]])
{
    const uint i = gid.x, seq = gid.y;
    if (i >= d || seq >= batch) return;
    device const half* tbl = (device const half*)(weights + w_off);
    out[(ulong)seq * d + i] = tbl[(ulong)toks[seq] * d + i];
}

// Scale the embedding by sqrt(d_model) across a batch (Gemma).
kernel void scale_embed_batch(device half* x       [[buffer(0)]],
                              constant uint& d     [[buffer(1)]],
                              constant float& mul  [[buffer(2)]],
                              constant uint& batch [[buffer(3)]],
                              uint3 gid [[thread_position_in_grid]])
{
    const uint i = gid.x, seq = gid.y;
    if (i >= d || seq >= batch) return;
    const ulong o = (ulong)seq * d + i;
    x[o] = half(float(x[o]) * mul);
}

// RoPE across a batch. Each sequence sits at its own position, so the
// angle is per sequence -- applying one position to the whole batch is
// the error that produces fluent output with the word order of whichever
// sequence happened to be first.
kernel void rope_batch(device half* x            [[buffer(0)]],
                       device const uint* pos    [[buffer(1)]],
                       constant uint& n_heads    [[buffer(2)]],
                       constant uint& head_dim   [[buffer(3)]],
                       constant float& theta     [[buffer(4)]],
                       constant uint& batch      [[buffer(5)]],
                       uint3 gid [[thread_position_in_grid]])
{
    const uint half_dim = head_dim / 2;
    const uint j = gid.x;            // index within the half-rotation
    const uint head = gid.y;
    const uint seq = gid.z;
    if (j >= half_dim || head >= n_heads || seq >= batch) return;

    // pow with a NEGATIVE exponent, not 1/pow with a positive one.
    // The two are equal in real arithmetic and differ in float: the
    // reciprocal rounds a second time, and that error rides every
    // position's angle. It survived four models and showed up on the
    // fifth as an argmax that flipped between two close logits around
    // position 8 -- fluent output that slowly stops tracking order.
    // Must stay identical to rope_inplace in model.rs.
    const float freq = pow(theta, -float(2 * j) / float(head_dim));
    const float ang = float(pos[seq]) * freq;
    const float c = cos(ang), s = sin(ang);

    device half* h = x + ((ulong)seq * n_heads + head) * head_dim;
    const float a = float(h[j]), b = float(h[j + half_dim]);
    h[j]            = half(a * c - b * s);
    h[j + half_dim] = half(a * s + b * c);
}

// Append each sequence's K and V into its own page.
kernel void kv_append_batch(device const half* k      [[buffer(0)]],
                            device const half* v      [[buffer(1)]],
                            device half* k_pages      [[buffer(2)]],
                            device half* v_pages      [[buffer(3)]],
                            device const uint* btable [[buffer(4)]],
                            device const uint* lens   [[buffer(5)]],
                            constant uint& n_kv_heads [[buffer(6)]],
                            constant uint& head_dim   [[buffer(7)]],
                            constant uint& page_size  [[buffer(8)]],
                            constant uint& max_pages  [[buffer(9)]],
                            constant uint& batch      [[buffer(10)]],
                            uint3 gid [[thread_position_in_grid]])
{
    const uint i = gid.x;                   // index within n_kv_heads*head_dim
    const uint seq = gid.y;
    const uint kvdim = n_kv_heads * head_dim;
    if (i >= kvdim || seq >= batch) return;

    // `lens` holds the length AFTER the append, so the new token sits
    // at len-1.
    const uint pos = lens[seq] - 1;
    const uint page = btable[(ulong)seq * max_pages + pos / page_size];
    const uint slot = pos % page_size;
    const ulong base = ((ulong)page * page_size + slot) * kvdim + i;
    k_pages[base] = k[(ulong)seq * kvdim + i];
    v_pages[base] = v[(ulong)seq * kvdim + i];
}

// Gemma's final-logit cap across a batch.
kernel void softcap_logits_batch(device float* logits [[buffer(0)]],
                                 constant uint& n     [[buffer(1)]],
                                 constant float& cap  [[buffer(2)]],
                                 constant uint& batch [[buffer(3)]],
                                 uint3 gid [[thread_position_in_grid]])
{
    const uint i = gid.x, seq = gid.y;
    if (cap == 0.0f || i >= n || seq >= batch) return;
    const ulong o = (ulong)seq * n + i;
    logits[o] = cap * tanh(logits[o] / cap);
}

// Greedy argmax per sequence, one threadgroup each.
kernel void argmax_batch(device const float* logits [[buffer(0)]],
                         device uint* out           [[buffer(1)]],
                         constant uint& n           [[buffer(2)]],
                         constant uint& batch       [[buffer(3)]],
                         uint3 gid  [[threadgroup_position_in_grid]],
                         uint3 tid3 [[thread_position_in_threadgroup]],
                         uint3 tpg  [[threads_per_threadgroup]])
{
    const uint seq = gid.x;
    if (seq >= batch) return;
    device const float* ls = logits + (ulong)seq * n;
    const uint tid = tid3.x, nt = tpg.x;

    float best = -INFINITY;
    uint arg = 0;
    for (uint i = tid; i < n; i += nt) {
        if (ls[i] > best) { best = ls[i]; arg = i; }
    }
    threadgroup float sh_v[256];
    threadgroup uint  sh_i[256];
    sh_v[tid] = best; sh_i[tid] = arg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = nt / 2; s > 0; s >>= 1) {
        if (tid < s && sh_v[tid + s] > sh_v[tid]) {
            sh_v[tid] = sh_v[tid + s];
            sh_i[tid] = sh_i[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out[seq] = sh_i[0];
}
"#;

/// Batched quantised matvec and attention.
///
/// Kept in a separate source from the elementwise kernels above because
/// both need the `OffQ4` and `AttnParams` struct definitions, which must
/// stay byte-identical to their single-token counterparts: the host
/// sends one struct to every kernel that takes it, so a field added in
/// one place and not the other shifts every field after it.
pub const BATCHED_MATMUL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Must match `OffQ4` in matmul.rs field for field.
struct OffQ4 {
    ulong w;
    ulong s;
    ulong b;
    ulong bias;
    uint rows;
    uint cols;
    uint group;
    uint has_bias;
};

// One threadgroup per (row, sequence). `x_stride` and `out_stride` are
// element counts, not bytes: the activation rows are d_model apart but
// the output rows are `rows` apart, and they are rarely equal.
// Four weight rows per simdgroup, activation cached in registers.
//
// From llama.cpp's mul_vec_q_n_f32_impl, which reaches 112 GB/s on
// this chip where ours reaches 55. The activation slice for a word is
// loaded ONCE and multiplied against every row the simdgroup owns, so
// the loads that dominate a batch-1 matvec issue a quarter as often.
//
// An earlier attempt at "more rows per threadgroup" gained nothing
// because it kept the activation read inside the row loop. This one
// does hoist it, and measures:
//
//   baseline (1 row/threadgroup)   36.3 tok/s
//   NR0=4, nsg=1                   37.3
//   NR0=4, nsg=2                   36.7
//   NR0=4, nsg=4                   31.5
//   NR0=8, nsg=1 or 2              36.1
//
// 3%, not the 2x the GB/s numbers suggested.
//
// The shift-free unpack below was then added too -- both of
// llama.cpp's tricks, ported. It measured 36.4 against 37.3 with
// plain shifts, so it does not help here either.
//
// Neither trick moved the number, and time per layer is NOT constant
// across models (30us on llama-1B, 2841us on olmoe), so this is not
// dispatch overhead either. It scales with weights: we are genuinely
// reading memory at 55 GB/s where ollama reads at 112, and the
// reason is not in the arithmetic.
#define NR0 4

kernel void q4_matvec_rows4(
    device const uchar* weights [[buffer(0)]],
    device const half*  x       [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    constant OffQ4&     p       [[buffer(3)]],
    constant uint&      batch   [[buffer(4)]],
    constant uint&      x_stride   [[buffer(5)]],
    constant uint&      out_stride [[buffer(6)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tpg  [[threads_per_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    const uint nsg = tpg.x >> 5;
    const uint row0 = (gid.x * nsg + sgid) * NR0;
    const uint seq = gid.y;
    if (seq >= batch) return;

    const uint words_per_row = p.cols >> 3;
    const uint groups_per_row = p.cols / p.group;
    const uint words_per_group = p.group >> 3;

    device const uint* wbase = (device const uint*)(weights + p.w);
    device const half* sbase = (device const half*)(weights + p.s);
    device const half* bbase = (device const half*)(weights + p.b);
    device const half* xs = x + (ulong)seq * x_stride;

    float sumf[NR0] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint v = lane; v < words_per_row; v += 32) {
        // One activation load serving every row this simdgroup owns.
        device const half4* x4 = (device const half4*)(xs + (v << 3));
        const float4 xa = float4(x4[0]);
        const float4 xb = float4(x4[1]);
        const float sumy = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
        const uint g = v / words_per_group;

        // Shift-free unpack, after llama.cpp's block_q_n_dot_y.
        //
        // A nibble masked in place is already scaled by its bit
        // position: (w & 0x0F00) is the nibble times 256. Dividing the
        // matching activation by 256 cancels that, so the nibble never
        // has to be shifted down. Eight shifts per word disappear.
        //
        // Reading the word as two uint16 halves bounds the divisors to
        // 1, 16, 256 and 4096 -- a single uint32 would need up to
        // 2^28, which underflows f16 activations.
        const float4 xar = xa / float4(1.0f, 16.0f, 256.0f, 4096.0f);
        const float4 xbr = xb / float4(1.0f, 16.0f, 256.0f, 4096.0f);

        for (uint r = 0; r < NR0; ++r) {
            const uint row = row0 + r;
            if (row >= p.rows) continue;
            const uint word = wbase[(ulong)row * words_per_row + v];
            const float sv = float(sbase[(ulong)row * groups_per_row + g]);
            const float bv = float(bbase[(ulong)row * groups_per_row + g]);
            const uint lo = word & 0xFFFF, hi = word >> 16;
            float4 na, nb;
            na.x = float(lo & 0x000F);  na.y = float(lo & 0x00F0);
            na.z = float(lo & 0x0F00);  na.w = float(lo & 0xF000);
            nb.x = float(hi & 0x000F);  nb.y = float(hi & 0x00F0);
            nb.z = float(hi & 0x0F00);  nb.w = float(hi & 0xF000);
            sumf[r] += sv * (dot(na,xar)+dot(nb,xbr)) + bv * sumy;
        }
    }

    // simd_sum is a whole-simdgroup operation: every lane reaches
    // every call, so this loop carries no row-bound guard.
    for (uint r = 0; r < NR0; ++r) {
        const float tot = simd_sum(sumf[r]);
        const uint row = row0 + r;
        if (lane == 0 && row < p.rows) {
            float t = tot;
            if (p.has_bias)
                t += float(((device const half*)(weights + p.bias))[row]);
            out[(ulong)seq * out_stride + row] = t;
        }
    }
}

// q, k and v in one dispatch.
//
// They read the same normalised activation and differ only in which
// weight matrix and which output buffer, so three dispatches became
// one over the concatenated row space. Measured on this M5 a step
// spends 14.3 ms of its 27.5 ms in per-dispatch overhead -- about
// 46us each across ~312 dispatches -- so removing two per layer is
// 52 fewer on a 26-layer model.
//
// The activation is also read from DRAM once instead of three times.
kernel void q4_qkv_fused_mtl(
    device const uchar* weights [[buffer(0)]],
    device const half*  x       [[buffer(1)]],
    device float*       outq    [[buffer(2)]],
    device float*       outk    [[buffer(3)]],
    device float*       outv    [[buffer(4)]],
    constant OffQ4&     pq      [[buffer(5)]],
    constant OffQ4&     pk      [[buffer(6)]],
    constant OffQ4&     pv      [[buffer(7)]],
    constant uint&      batch   [[buffer(8)]],
    constant uint&      x_stride [[buffer(9)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    const uint row_all = gid.x, seq = gid.y;
    if (seq >= batch) return;

    // Pick the matrix this threadgroup belongs to. The branch is at
    // threadgroup granularity, so no simdgroup diverges.
    OffQ4 p;
    device float* out;
    uint row;
    if (row_all < pq.rows)                   { p = pq; out = outq; row = row_all; }
    else if (row_all < pq.rows + pk.rows)    { p = pk; out = outk; row = row_all - pq.rows; }
    else if (row_all < pq.rows + pk.rows + pv.rows) {
        p = pv; out = outv; row = row_all - pq.rows - pk.rows;
    } else return;

    const uint tid = tid3.x, tcount = tpg.x;
    const uint words_per_row = p.cols >> 3;
    const uint quads = words_per_row >> 2;
    const uint groups_per_row = p.cols / p.group;
    const uint words_per_group = p.group >> 3;

    device const uint4* wr =
        (device const uint4*)(weights + p.w) + (ulong)row * quads;
    device const half* sc =
        (device const half*)(weights + p.s) + (ulong)row * groups_per_row;
    device const half* bi =
        (device const half*)(weights + p.b) + (ulong)row * groups_per_row;
    device const half* xs = x + (ulong)seq * x_stride;

    float acc = 0.0f;
    for (uint q = tid; q < quads; q += tcount) {
        const uint4 packed = wr[q];
        const uint vbase = q << 2;
        for (uint j = 0; j < 4; ++j) {
            const uint v = vbase + j;
            const uint g = v / words_per_group;
            device const half4* x4 = (device const half4*)(xs + (v << 3));
            const float4 xa = float4(x4[0]);
            const float4 xb = float4(x4[1]);
            const float sx = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            const uint word = (j==0)?packed.x:(j==1)?packed.y:(j==2)?packed.z:packed.w;
            float4 na, nb;
            na.x=float((word>>0)&0xF);  na.y=float((word>>4)&0xF);
            na.z=float((word>>8)&0xF);  na.w=float((word>>12)&0xF);
            nb.x=float((word>>16)&0xF); nb.y=float((word>>20)&0xF);
            nb.z=float((word>>24)&0xF); nb.w=float((word>>28)&0xF);
            acc += float(sc[g]) * (dot(na,xa)+dot(nb,xb)) + float(bi[g]) * sx;
        }
    }

    acc = simd_sum(acc);
    threadgroup float partial[32];
    if (lane == 0) partial[sgid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const uint nsg = (tcount + 31) / 32;
        float t = 0.0f;
        for (uint i = 0; i < nsg; ++i) t += partial[i];
        if (p.has_bias)
            t += float(((device const half*)(weights + p.bias))[row]);
        out[(ulong)seq * p.rows + row] = t;
    }
}

// Split-K matvec: several threadgroups share one row.
//
// q4_matvec_batch gives a whole row to one threadgroup, which then
// walks all K columns in order. Each load waits on the last, so the
// memory system never has enough in flight to hide DRAM latency.
//
// Measured on this M5, holding bytes constant and changing only the
// shape (timed properly, many dispatches per command buffer):
//
//   rows   cols     MB    GB/s
//   2304   2304    2.7    48.7
//   4608   1152    2.7    87.6     <- half the K, nearly double
//   9216   2304   10.6   114.0
//
// So the K walk is the limit. Here SPLIT threadgroups each cover
// 1/SPLIT of the row and atomically add their partial sum, which
// gives SPLIT times as many independent loads in flight per row.
//
// The output must be zeroed first: this accumulates rather than
// assigns, and float atomics have no ordering guarantee, so the bias
// is applied by the caller's cast step rather than here.
kernel void q4_matvec_splitk(
    device const uchar* weights [[buffer(0)]],
    device const half*  x       [[buffer(1)]],
    device atomic_float* out    [[buffer(2)]],
    constant OffQ4&     p       [[buffer(3)]],
    constant uint&      batch   [[buffer(4)]],
    constant uint&      x_stride   [[buffer(5)]],
    constant uint&      out_stride [[buffer(6)]],
    constant uint&      split   [[buffer(7)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    const uint row = gid.x, part = gid.y, seq = gid.z;
    if (row >= p.rows || part >= split || seq >= batch) return;

    const uint tid = tid3.x, tcount = tpg.x;
    const uint words_per_row = p.cols >> 3;
    const uint groups_per_row = p.cols / p.group;
    const uint words_per_group = p.group >> 3;

    // This threadgroup's slice of K.
    const uint per_part = (words_per_row + split - 1) / split;
    const uint w0 = part * per_part;
    const uint w1 = min(w0 + per_part, words_per_row);

    device const uint* wr =
        (device const uint*)(weights + p.w) + (ulong)row * words_per_row;
    device const half* sc =
        (device const half*)(weights + p.s) + (ulong)row * groups_per_row;
    device const half* bi =
        (device const half*)(weights + p.b) + (ulong)row * groups_per_row;
    device const half* xs = x + (ulong)seq * x_stride;

    float acc = 0.0f;
    for (uint v = w0 + tid; v < w1; v += tcount) {
        const uint g = v / words_per_group;
        device const half4* x4 = (device const half4*)(xs + (v << 3));
        const float4 xa = float4(x4[0]);
        const float4 xb = float4(x4[1]);
        const float sx = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
        const uint word = wr[v];
        float4 na, nb;
        na.x=float((word>>0)&0xF);  na.y=float((word>>4)&0xF);
        na.z=float((word>>8)&0xF);  na.w=float((word>>12)&0xF);
        nb.x=float((word>>16)&0xF); nb.y=float((word>>20)&0xF);
        nb.z=float((word>>24)&0xF); nb.w=float((word>>28)&0xF);
        acc += float(sc[g]) * (dot(na,xa)+dot(nb,xb)) + float(bi[g]) * sx;
    }

    acc = simd_sum(acc);
    threadgroup float partial[32];
    if (lane == 0) partial[sgid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const uint nsg = (tcount + 31) / 32;
        float t = 0.0f;
        for (uint i = 0; i < nsg; ++i) t += partial[i];
        atomic_fetch_add_explicit(&out[(ulong)seq * out_stride + row],
                                  t, memory_order_relaxed);
    }
}

// Zero a f32 buffer, so the split-K accumulate starts from a known
// value. Cheaper than a blit and stays inside the same encoder.
kernel void zero_f32(
    device float* buf [[buffer(0)]],
    constant uint& n  [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) buf[gid] = 0.0f;
}

kernel void q4_matvec_batch(
    device const uchar* weights [[buffer(0)]],
    device const half*  x       [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    constant OffQ4&     p       [[buffer(3)]],
    constant uint&      batch   [[buffer(4)]],
    constant uint&      x_stride   [[buffer(5)]],
    constant uint&      out_stride [[buffer(6)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    const uint row = gid.x, seq = gid.y;
    if (row >= p.rows || seq >= batch) return;

    const uint tid = tid3.x, tcount = tpg.x;
    const uint words_per_row = p.cols >> 3;
    const uint quads = words_per_row >> 2;
    const uint groups_per_row = p.cols / p.group;

    device const uint4* wr =
        (device const uint4*)(weights + p.w) + (ulong)row * quads;
    device const half* sc =
        (device const half*)(weights + p.s) + (ulong)row * groups_per_row;
    device const half* bi =
        (device const half*)(weights + p.b) + (ulong)row * groups_per_row;
    device const half* xs = x + (ulong)seq * x_stride;

    const uint words_per_group = p.group >> 3;
    float acc = 0.0f;
    for (uint q = tid; q < quads; q += tcount) {
        const uint4 packed = wr[q];
        const uint vbase = q << 2;
        for (uint j = 0; j < 4; ++j) {
            const uint v = vbase + j;
            const uint g = v / words_per_group;
            device const half4* x4 = (device const half4*)(xs + (v << 3));
            const float4 xa = float4(x4[0]);
            const float4 xb = float4(x4[1]);
            const float sx = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            const uint word = (j==0)?packed.x:(j==1)?packed.y:(j==2)?packed.z:packed.w;
            float4 na, nb;
            na.x=float((word>>0)&0xF);  na.y=float((word>>4)&0xF);
            na.z=float((word>>8)&0xF);  na.w=float((word>>12)&0xF);
            nb.x=float((word>>16)&0xF); nb.y=float((word>>20)&0xF);
            nb.z=float((word>>24)&0xF); nb.w=float((word>>28)&0xF);
            acc += float(sc[g]) * (dot(na,xa)+dot(nb,xb)) + float(bi[g]) * sx;
        }
    }

    acc = simd_sum(acc);
    threadgroup float partial[32];
    if (lane == 0) partial[sgid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const uint nsg = (tcount + 31) / 32;
        float t = 0.0f;
        for (uint i = 0; i < nsg; ++i) t += partial[i];
        if (p.has_bias) {
            t += float(((device const half*)(weights + p.bias))[row]);
        }
        out[(ulong)seq * out_stride + row] = t;
    }
}

// Cast f32 -> f16 across a batch, honouring differing strides.
kernel void cast_f32_f16_batch(device const float* src [[buffer(0)]],
                               device half* dst        [[buffer(1)]],
                               constant uint& n        [[buffer(2)]],
                               constant uint& src_stride [[buffer(3)]],
                               constant uint& dst_stride [[buffer(4)]],
                               constant uint& batch    [[buffer(5)]],
                               uint3 gid [[thread_position_in_grid]])
{
    const uint i = gid.x, seq = gid.y;
    if (i >= n || seq >= batch) return;
    dst[(ulong)seq * dst_stride + i] = half(src[(ulong)seq * src_stride + i]);
}

#define ATTN_MAX_HEAD_DIM 256

// Must match `AttnParams` in attention.rs field for field.
struct AttnParams {
    uint n_seqs;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint page_size;
    uint max_pages;
    float scale;
    uint window;
    float softcap;
};

// Paged attention across a batch: one threadgroup per (sequence, head).
//
// This is the single-sequence kernel with `seq` taken from the grid
// rather than fixed at 0, and every per-sequence quantity -- length,
// block table, q and out rows -- indexed by it.
// Attention with head_dim split across lanes.
//
// The existing kernel gives every thread the whole output vector:
//
//     float acc[ATTN_MAX_HEAD_DIM];   // 256 floats = 1 KB per thread
//
// and combines them through sh_acc[8][256], 8 KB of threadgroup
// memory. llama.cpp's kernel_flash_attn_ext_vec instead declares
// `o4_t lo[Q][DV4/NL]` -- head_dim divided across lanes -- so each
// thread holds head_dim/NL values and the reduction happens inside a
// simdgroup with no shared accumulator.
//
// maxTotalThreadsPerThreadgroup reads 1024 either way, so nothing is
// spilling; what differs is how many THREADGROUPS stay resident per
// core, which registers and threadgroup memory per group decide. Ours
// uses about 8x more of both, and attention measured 10.3 ms of a
// 27.6 ms step.
//
// Here one simdgroup handles one (seq, head). Every lane walks the
// whole sequence -- so each sees the same scores and needs no score
// exchange -- but owns only its slice of head_dim. m and l are
// identical across lanes by construction.
#define ATTN_LANE_VEC (ATTN_MAX_HEAD_DIM / 32 / 4)   // float4 per lane

kernel void paged_attention_lane(
    device const half*  q           [[buffer(0)]],
    device const half*  k_pages     [[buffer(1)]],
    device const half*  v_pages     [[buffer(2)]],
    device const uint*  block_table [[buffer(3)]],
    device const uint*  seq_lens    [[buffer(4)]],
    device half*        out         [[buffer(5)]],
    constant AttnParams& p          [[buffer(6)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint seq = gid.x, head = gid.y;
    if (seq >= p.n_seqs || head >= p.n_heads) return;
    if (p.head_dim > ATTN_MAX_HEAD_DIM) return;

    const uint len = seq_lens[seq];
    if (len == 0) return;
    const uint first = (p.window != 0 && len > p.window) ? (len - p.window) : 0u;

    const uint hd = p.head_dim, hd4 = hd >> 2;
    const uint group   = p.n_heads / p.n_kv_heads;
    const uint kv_head = head / group;
    device const half4* qv4 =
        (device const half4*)(q + ((ulong)seq * p.n_heads + head) * hd);

    // This lane's slice of head_dim, in float4 units.
    const uint vec_per_lane = (hd4 + 31) / 32;

    float m_i = -INFINITY, l_i = 0.0f;
    float4 acc[ATTN_LANE_VEC];
    for (uint i = 0; i < ATTN_LANE_VEC; ++i) acc[i] = float4(0.0f);

    for (uint pos = first; pos < len; ++pos) {
        const uint page = block_table[(ulong)seq * p.max_pages + pos / p.page_size];
        const uint slot = pos % p.page_size;
        const ulong base = ((ulong)page * p.page_size + slot) * p.n_kv_heads * hd
                           + (ulong)kv_head * hd;

        // Every lane computes the same score, from its own slice of
        // the dot product reduced across the simdgroup.
        device const half4* kv4 = (device const half4*)(k_pages + base);
        float partial = 0.0f;
        for (uint i = 0; i < vec_per_lane; ++i) {
            const uint d = lane + i * 32;
            if (d < hd4) {
                const float4 pr = float4(qv4[d]) * float4(kv4[d]);
                partial += pr.x + pr.y + pr.z + pr.w;
            }
        }
        float dot = simd_sum(partial) * p.scale;
        if (p.softcap != 0.0f) dot = p.softcap * tanh(dot / p.softcap);

        const float m_new = max(m_i, dot);
        const float corr = exp(m_i - m_new);
        const float w = exp(dot - m_new);

        device const half4* vv4 = (device const half4*)(v_pages + base);
        for (uint i = 0; i < vec_per_lane; ++i) {
            const uint d = lane + i * 32;
            if (d < hd4) acc[i] = acc[i] * corr + float4(vv4[d]) * w;
        }
        l_i = l_i * corr + w;
        m_i = m_new;
    }

    // No cross-thread reduction: m and l are already identical in
    // every lane, and each lane owns a disjoint slice of the output.
    const float inv = (l_i > 0.0f) ? 1.0f / l_i : 0.0f;
    device half4* o4 = (device half4*)(out + ((ulong)seq * p.n_heads + head) * hd);
    for (uint i = 0; i < vec_per_lane; ++i) {
        const uint d = lane + i * 32;
        if (d < hd4) o4[d] = half4(acc[i] * inv);
    }
}

// Chunked attention: the KV scan split across threadgroups.
//
// paged_attention_batch dispatches (batch, n_heads, 1). A batch-1
// Gemma-2 has 8 heads, so eight threadgroups run on a ten-core GPU
// and each scans the whole KV cache alone. Measured by stubbing the
// dispatch out, attention is 10.3 ms of a 27.6 ms step.
//
// This adds a chunk axis, as the CUDA backend already has: chunk c
// covers its slice of the sequence and writes a partial (max, sum,
// accumulator), and attention_merge_batch combines them with the same
// online-softmax rescaling the single kernel uses internally.
kernel void paged_attention_chunked(
    device const half*  q           [[buffer(0)]],
    device const half*  k_pages     [[buffer(1)]],
    device const half*  v_pages     [[buffer(2)]],
    device const uint*  block_table [[buffer(3)]],
    device const uint*  seq_lens    [[buffer(4)]],
    device float*       part_acc    [[buffer(5)]],
    device float*       part_m      [[buffer(6)]],
    device float*       part_l      [[buffer(7)]],
    constant AttnParams& p          [[buffer(8)]],
    constant uint&      n_chunks    [[buffer(9)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]])
{
    const uint seq = gid.x, head = gid.y, chunk = gid.z;
    if (seq >= p.n_seqs || head >= p.n_heads || chunk >= n_chunks) return;
    if (p.head_dim > ATTN_MAX_HEAD_DIM) return;

    const uint hd = p.head_dim;
    const ulong pbase = ((ulong)seq * p.n_heads + head) * n_chunks + chunk;

    const uint len = seq_lens[seq];
    const uint first = (p.window != 0 && len > p.window) ? (len - p.window) : 0u;

    // This chunk's slice of the sequence.
    const uint span = (len > first) ? (len - first) : 0u;
    const uint per = (span + n_chunks - 1) / n_chunks;
    const uint lo = first + chunk * per;
    const uint hi = min(lo + per, len);

    const uint tid = tid3.x, tcount = tpg.x;

    if (len == 0 || lo >= hi) {
        if (tid == 0) {
            part_m[pbase] = -INFINITY;
            part_l[pbase] = 0.0f;
            for (uint d = 0; d < hd; ++d) part_acc[pbase * hd + d] = 0.0f;
        }
        return;
    }

    const uint group   = p.n_heads / p.n_kv_heads;
    const uint kv_head = head / group;
    device const half* qv = q + ((ulong)seq * p.n_heads + head) * hd;

    float m_i = -INFINITY, l_i = 0.0f;
    float acc[ATTN_MAX_HEAD_DIM];
    for (uint d = 0; d < hd; ++d) acc[d] = 0.0f;

    for (uint pos = lo + tid; pos < hi; pos += tcount) {
        const uint page = block_table[(ulong)seq * p.max_pages + pos / p.page_size];
        const uint slot = pos % p.page_size;
        const ulong base = ((ulong)page * p.page_size + slot) * p.n_kv_heads * hd
                           + (ulong)kv_head * hd;

        device const half4* kv4 = (device const half4*)(k_pages + base);
        device const half4* qv4 = (device const half4*)qv;
        const uint hd4 = hd >> 2;
        float4 dotv = float4(0.0f);
        for (uint d = 0; d < hd4; ++d) dotv += float4(qv4[d]) * float4(kv4[d]);
        float dot = (dotv.x + dotv.y + dotv.z + dotv.w) * p.scale;
        if (p.softcap != 0.0f) dot = p.softcap * tanh(dot / p.softcap);

        const float m_new = max(m_i, dot);
        const float corr = exp(m_i - m_new);
        const float w = exp(dot - m_new);

        device const half4* vv4 = (device const half4*)(v_pages + base);
        for (uint d = 0; d < hd4; ++d) {
            const float4 val = float4(vv4[d]);
            const uint b = d << 2;
            acc[b+0] = acc[b+0]*corr + w*val.x;
            acc[b+1] = acc[b+1]*corr + w*val.y;
            acc[b+2] = acc[b+2]*corr + w*val.z;
            acc[b+3] = acc[b+3]*corr + w*val.w;
        }
        l_i = l_i*corr + w;
        m_i = m_new;
    }

    // Combine this threadgroup's threads, then write one partial.
    const uint MAX_SLOTS = 8;
    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_acc[8][ATTN_MAX_HEAD_DIM];

    for (uint s = tid; s < MAX_SLOTS; s += tcount) {
        sh_m[s] = -INFINITY;
        sh_l[s] = 0.0f;
        for (uint d = 0; d < hd; ++d) sh_acc[s][d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my_slot = tid % MAX_SLOTS;
    const uint rounds  = (tcount + MAX_SLOTS - 1) / MAX_SLOTS;
    for (uint r = 0; r < rounds; ++r) {
        if (tid / MAX_SLOTS == r) {
            const float m_new = max(sh_m[my_slot], m_i);
            const float c_s = (sh_m[my_slot] == -INFINITY)
                ? 0.0f : exp(sh_m[my_slot] - m_new);
            const float c_t = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
            for (uint d = 0; d < hd; ++d)
                sh_acc[my_slot][d] = sh_acc[my_slot][d]*c_s + acc[d]*c_t;
            sh_l[my_slot] = sh_l[my_slot]*c_s + l_i*c_t;
            sh_m[my_slot] = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float m_f = -INFINITY, l_f = 0.0f;
        float out_acc[ATTN_MAX_HEAD_DIM];
        for (uint d = 0; d < hd; ++d) out_acc[d] = 0.0f;
        for (uint s = 0; s < MAX_SLOTS; ++s) {
            if (sh_m[s] == -INFINITY) continue;
            const float m_new = max(m_f, sh_m[s]);
            const float c_f = (m_f == -INFINITY) ? 0.0f : exp(m_f - m_new);
            const float c_s = exp(sh_m[s] - m_new);
            for (uint d = 0; d < hd; ++d)
                out_acc[d] = out_acc[d]*c_f + sh_acc[s][d]*c_s;
            l_f = l_f*c_f + sh_l[s]*c_s;
            m_f = m_new;
        }
        part_m[pbase] = m_f;
        part_l[pbase] = l_f;
        for (uint d = 0; d < hd; ++d) part_acc[pbase * hd + d] = out_acc[d];
    }
}

// Combine the per-chunk partials with the same online-softmax
// rescaling the chunk kernel uses across its own threads.
kernel void attention_merge_batch(
    device const float* part_acc [[buffer(0)]],
    device const float* part_m   [[buffer(1)]],
    device const float* part_l   [[buffer(2)]],
    device half*        out      [[buffer(3)]],
    constant AttnParams& p       [[buffer(4)]],
    constant uint&      n_chunks [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg [[threads_per_threadgroup]])
{
    const uint seq = gid.x, head = gid.y;
    if (seq >= p.n_seqs || head >= p.n_heads) return;
    const uint hd = p.head_dim;
    const uint tid = tid3.x, tcount = tpg.x;
    const ulong base = ((ulong)seq * p.n_heads + head) * n_chunks;

    // One pass for the running max and sum, shared by every thread.
    threadgroup float sh_m, sh_l;
    if (tid == 0) {
        float m_f = -INFINITY, l_f = 0.0f;
        for (uint c = 0; c < n_chunks; ++c) {
            const float mc = part_m[base + c];
            if (mc == -INFINITY) continue;
            const float m_new = max(m_f, mc);
            const float c_f = (m_f == -INFINITY) ? 0.0f : exp(m_f - m_new);
            l_f = l_f * c_f + part_l[base + c] * exp(mc - m_new);
            m_f = m_new;
        }
        sh_m = m_f;
        sh_l = l_f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float m_f = sh_m, l_f = sh_l;
    const float inv = (l_f > 0.0f) ? 1.0f / l_f : 0.0f;

    // Each thread owns a slice of head_dim.
    for (uint d = tid; d < hd; d += tcount) {
        float v = 0.0f;
        for (uint c = 0; c < n_chunks; ++c) {
            const float mc = part_m[base + c];
            if (mc == -INFINITY) continue;
            v += part_acc[(base + c) * hd + d] * exp(mc - m_f);
        }
        out[((ulong)seq * p.n_heads + head) * hd + d] = half(v * inv);
    }
}

kernel void paged_attention_batch(
    device const half*  q           [[buffer(0)]],
    device const half*  k_pages     [[buffer(1)]],
    device const half*  v_pages     [[buffer(2)]],
    device const uint*  block_table [[buffer(3)]],
    device const uint*  seq_lens    [[buffer(4)]],
    device half*        out         [[buffer(5)]],
    constant AttnParams& p          [[buffer(6)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]])
{
    const uint seq = gid.x, head = gid.y;
    if (seq >= p.n_seqs || head >= p.n_heads) return;
    if (p.head_dim > ATTN_MAX_HEAD_DIM) return;

    const uint len = seq_lens[seq];
    if (len == 0) return;
    const uint first = (p.window != 0 && len > p.window) ? (len - p.window) : 0u;

    const uint tid = tid3.x, tcount = tpg.x;
    const uint group   = p.n_heads / p.n_kv_heads;
    const uint kv_head = head / group;
    const uint hd = p.head_dim;
    device const half* qv = q + ((ulong)seq * p.n_heads + head) * hd;

    float m_i = -INFINITY, l_i = 0.0f;
    float acc[ATTN_MAX_HEAD_DIM];
    for (uint d = 0; d < hd; ++d) acc[d] = 0.0f;

    for (uint pos = first + tid; pos < len; pos += tcount) {
        const uint page = block_table[(ulong)seq * p.max_pages + pos / p.page_size];
        const uint slot = pos % p.page_size;
        const ulong base = ((ulong)page * p.page_size + slot) * p.n_kv_heads * hd
                           + (ulong)kv_head * hd;

        device const half4* kv4 = (device const half4*)(k_pages + base);
        device const half4* qv4 = (device const half4*)qv;
        const uint hd4 = hd >> 2;
        float4 dotv = float4(0.0f);
        for (uint d = 0; d < hd4; ++d) dotv += float4(qv4[d]) * float4(kv4[d]);
        float dot = (dotv.x + dotv.y + dotv.z + dotv.w) * p.scale;
        if (p.softcap != 0.0f) dot = p.softcap * tanh(dot / p.softcap);

        const float m_new = max(m_i, dot);
        const float corr = exp(m_i - m_new);
        const float w = exp(dot - m_new);

        device const half4* vv4 = (device const half4*)(v_pages + base);
        for (uint d = 0; d < hd4; ++d) {
            const float4 val = float4(vv4[d]);
            const uint b = d << 2;
            acc[b+0] = acc[b+0]*corr + w*val.x;
            acc[b+1] = acc[b+1]*corr + w*val.y;
            acc[b+2] = acc[b+2]*corr + w*val.z;
            acc[b+3] = acc[b+3]*corr + w*val.w;
        }
        l_i = l_i*corr + w;
        m_i = m_new;
    }

    // Reduce across the threadgroup. Eight slots, as in the single
    // kernel: sh_acc dominates threadgroup memory and more slots cost
    // occupancy without buying parallelism.
    const uint MAX_SLOTS = 8;
    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_acc[8][ATTN_MAX_HEAD_DIM];

    for (uint s = tid; s < MAX_SLOTS; s += tcount) {
        sh_m[s] = -INFINITY;
        sh_l[s] = 0.0f;
        for (uint d = 0; d < hd; ++d) sh_acc[s][d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my_slot = tid % MAX_SLOTS;
    const uint rounds  = (tcount + MAX_SLOTS - 1) / MAX_SLOTS;
    for (uint r = 0; r < rounds; ++r) {
        if (tid / MAX_SLOTS == r) {
            const float m_new = max(sh_m[my_slot], m_i);
            const float c_s = (sh_m[my_slot] == -INFINITY)
                ? 0.0f : exp(sh_m[my_slot] - m_new);
            const float c_t = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
            for (uint d = 0; d < hd; ++d)
                sh_acc[my_slot][d] = sh_acc[my_slot][d]*c_s + acc[d]*c_t;
            sh_l[my_slot] = sh_l[my_slot]*c_s + l_i*c_t;
            sh_m[my_slot] = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float m_f = -INFINITY, l_f = 0.0f;
        float out_acc[ATTN_MAX_HEAD_DIM];
        for (uint d = 0; d < hd; ++d) out_acc[d] = 0.0f;
        for (uint s = 0; s < MAX_SLOTS; ++s) {
            if (sh_m[s] == -INFINITY) continue;
            const float m_new = max(m_f, sh_m[s]);
            const float c_f = (m_f == -INFINITY) ? 0.0f : exp(m_f - m_new);
            const float c_s = exp(sh_m[s] - m_new);
            for (uint d = 0; d < hd; ++d)
                out_acc[d] = out_acc[d]*c_f + sh_acc[s][d]*c_s;
            l_f = l_f*c_f + sh_l[s]*c_s;
            m_f = m_new;
        }
        device half* os = out + ((ulong)seq * p.n_heads + head) * hd;
        const float inv = (l_f > 0.0f) ? 1.0f / l_f : 0.0f;
        for (uint d = 0; d < hd; ++d) os[d] = half(out_acc[d] * inv);
    }
}

// ---------------------------------------------------------------
// Dequantise once per layer per step, then GEMM on the matrix units.
//
// The existing q4_matvec_batch dispatches one threadgroup per weight
// ROW. A row is ~2 KB, so each threadgroup reads a little, multiplies
// a little, and retires -- thousands of tiny jobs with almost nothing
// in flight. Measured on this M5 it sustains 18.4 GB/s while
// llama.cpp reaches 174.4 on the same chip, and the GPU reads 93%
// busy throughout, so it is working hard on the wrong shape of work.
//
// Same fix as the CUDA backend took today: unpack a matrix once into
// f16 (cost is per layer per step, flat in batch) and then run a
// blocked GEMM that uses the matrix units, instead of unpacking
// inside every dot product on general ALUs.

// One thread per packed word: reads scale and bias once for eight
// weights and writes 16 bytes as a single store. The CUDA version of
// this measured 1419 GB/s against 356 for one-thread-per-weight.
kernel void q4_dequantise_mtl(
    device const uchar* weights [[buffer(0)]],
    device half*        out     [[buffer(1)]],
    constant OffQ4&     p       [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint wpr = p.cols >> 3;
    const ulong total = (ulong)p.rows * wpr;
    if ((ulong)gid >= total) return;

    const uint row = gid / wpr, wi = gid % wpr;
    const uint word = ((device const uint*)(weights + p.w))[gid];
    const ulong g = (ulong)row * (p.cols / p.group) + (wi * 8) / p.group;
    const half s = ((device const half*)(weights + p.s))[g];
    const half b = ((device const half*)(weights + p.b))[g];

    device half* o = out + (ulong)gid * 8;
    for (uint k = 0; k < 8; ++k)
        o[k] = half(float((word >> (4 * k)) & 0xF)) * s + b;
}

// out[n][m] = a[m][k] * b[n][k]^T, all f16, using simdgroup_matrix.
//
// Apple's simdgroup_multiply_accumulate works on 8x8 fragments, so
// each simdgroup owns an 8x8 output tile and walks k in steps of 8.
// One threadgroup covers TM x TN of those tiles, which is what gives
// a block enough memory in flight to stop being latency-bound.
#define SG_TM 4
#define SG_TN 1

kernel void q4_gemm_sg(
    device const half*  a   [[buffer(0)]],   // [m][k] weights, f16
    device const half*  b   [[buffer(1)]],   // [n][k] activations
    device float*       out [[buffer(2)]],   // [n][m] f32
    constant uint&      m   [[buffer(3)]],
    constant uint&      n   [[buffer(4)]],
    constant uint&      k   [[buffer(5)]],
    constant uint&      out_stride [[buffer(6)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    // Each simdgroup takes one 8-row slice of m; the threadgroup
    // covers SG_TM of them.
    const uint m0 = (gid.x * SG_TM + sgid) * 8;
    const uint n0 = gid.y * 8;
    if (m0 >= m || n0 >= n) return;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 + 8 <= k; k0 += 8) {
        simdgroup_half8x8 fa, fb;
        // We want out[n][m] = sum_k b[n][k] * a[m][k].
        //
        // There is no transpose() for simdgroup_matrix, so the
        // transpose has to happen at load: simdgroup_load's last
        // argument transposes the tile as it is read. Loading a with
        // transpose gives the [k][m] orientation the multiply needs.
        simdgroup_load(fb, b + (ulong)n0 * k + k0, k);
        simdgroup_load(fa, a + (ulong)m0 * k + k0, k, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, fb, fa, acc);
    }

    // Store to a threadgroup staging tile, then write out the rows
    // that exist. simdgroup_store wants a contiguous 8x8.
    threadgroup float tile[SG_TM][64];
    simdgroup_store(acc, &tile[sgid][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0; i < 64; ++i) {
        const uint r = i / 8, c = i % 8;        // r indexes n, c indexes m
        const uint nn = n0 + r, mm = m0 + c;
        if (nn < n && mm < m)
            out[(ulong)nn * out_stride + mm] = tile[sgid][i];
    }
}

// act(gate) * up, f32 in and f16 out, so the down GEMM can read it.
// When the gate and up GEMMs are separate dispatches the fused
// activation inside moe_gate_up_batch has nowhere to live; this is it.
kernel void ffn_act_mul_sg(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device half*        out  [[buffer(2)]],
    constant uint&      nel  [[buffer(3)]],
    constant uint&      gelu [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= nel) return;
    const float g = gate[gid];
    float a;
    if (gelu != 0) {
        // tanh approximation, matching the kernel path.
        const float c = 0.7978845608f * (g + 0.044715f * g * g * g);
        a = 0.5f * g * (1.0f + tanh(c));
    } else {
        a = g / (1.0f + exp(-g));
    }
    out[gid] = half(a * up[gid]);
}
"#;

/// Batched MoE / dense-FFN kernels.
///
/// Grid is (row, slot, sequence): the expert chosen for a slot differs
/// per sequence, so `sel` is indexed `[seq][slot]` rather than `[slot]`.
/// A dense model is the degenerate case of one slot whose expert is
/// always 0, which keeps one code path instead of two.
pub const BATCHED_MOE_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Must match `OffMoe` in matmul.rs field for field.
struct OffMoe {
    ulong gw, gs, gb;
    ulong uw, us, ub;
    ulong dw, ds, db;
    uint d_model, ffn_dim, group_size, n_active;
    uint e_rows;
    uint d_rows;
    uint gelu;
};

inline float ffn_act(float v, uint gelu)
{
    if (gelu) {
        const float c = 0.7978845608028654f;
        const float inner = c * (v + 0.044715f * v * v * v);
        return 0.5f * v * (1.0f + tanh(inner));
    }
    return v / (1.0f + exp(-v));
}

inline float q4_dot8_off(uint word, device const half* xp, float s, float b)
{
    device const half4* x4 = (device const half4*)xp;
    const float4 xa = float4(x4[0]);
    const float4 xb = float4(x4[1]);
    const float sx = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
    float4 na, nb;
    na.x=float((word>>0)&0xF);  na.y=float((word>>4)&0xF);
    na.z=float((word>>8)&0xF);  na.w=float((word>>12)&0xF);
    nb.x=float((word>>16)&0xF); nb.y=float((word>>20)&0xF);
    nb.z=float((word>>24)&0xF); nb.w=float((word>>28)&0xF);
    return s * (dot(na,xa)+dot(nb,xb)) + b * sx;
}

// Split-K gate+up. The FFN is ~80% of a layer's weight read, and its
// K is d_model -- 2304 on a Gemma-2, the exact length where halving K
// nearly doubled measured bandwidth. One threadgroup walking all of it
// cannot keep enough loads in flight; SPLIT threadgroups each take a
// slice and accumulate atomically.
// Combine the split-K partials: act(gate) * up, f32 in, f16 out.
kernel void moe_act_combine(
    device const float* part [[buffer(0)]],   // [.. ][2*ffn] gate then up
    device half*        acts [[buffer(1)]],
    constant uint&      ffn  [[buffer(2)]],
    constant uint&      nel  [[buffer(3)]],
    constant uint&      gelu [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= nel) return;
    const uint slotbase = (gid / ffn) * 2 * ffn;
    const uint i = gid % ffn;
    const float g = part[slotbase + i];
    const float u = part[slotbase + ffn + i];
    float a;
    if (gelu != 0) {
        const float c = 0.7978845608f * (g + 0.044715f * g * g * g);
        a = 0.5f * g * (1.0f + tanh(c));
    } else {
        a = g / (1.0f + exp(-g));
    }
    acts[gid] = half(a * u);
}

kernel void moe_gate_up_splitk(
    device const uchar* weights [[buffer(0)]],
    device const half*  x       [[buffer(1)]],
    device const uint*  sel     [[buffer(2)]],
    device atomic_float* acts   [[buffer(3)]],
    constant OffMoe&    p       [[buffer(4)]],
    constant uint&      batch   [[buffer(5)]],
    constant uint&      split   [[buffer(6)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    // gid.x packs (row, part) so the slot/seq axes stay free.
    const uint row = gid.x / split, part = gid.x % split;
    const uint slot = gid.y, seq = gid.z;
    if (row >= p.ffn_dim || slot >= p.n_active || seq >= batch) return;

    const uint expert = sel[(ulong)seq * p.n_active + slot];
    const uint tid = tid3.x, tcount = tpg.x;
    const uint words_per_row = p.d_model >> 3;
    const uint groups_per_row = p.d_model / p.group_size;
    const uint words_per_group = p.group_size >> 3;

    const uint per_part = (words_per_row + split - 1) / split;
    const uint w0 = part * per_part;
    const uint w1 = min(w0 + per_part, words_per_row);

    const ulong wrow = (ulong)expert * p.e_rows + row;
    device const uint* wg = (device const uint*)(weights + p.gw) + wrow*words_per_row;
    device const uint* wu = (device const uint*)(weights + p.uw) + wrow*words_per_row;
    device const half* sg = (device const half*)(weights + p.gs) + wrow*groups_per_row;
    device const half* bg = (device const half*)(weights + p.gb) + wrow*groups_per_row;
    device const half* su = (device const half*)(weights + p.us) + wrow*groups_per_row;
    device const half* bu = (device const half*)(weights + p.ub) + wrow*groups_per_row;
    device const half* xs = x + (ulong)seq * p.d_model;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint v = w0 + tid; v < w1; v += tcount) {
        const uint g = v / words_per_group;
        device const half* xp = xs + (v << 3);
        acc_g += q4_dot8_off(wg[v], xp, float(sg[g]), float(bg[g]));
        acc_u += q4_dot8_off(wu[v], xp, float(su[g]), float(bu[g]));
    }

    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    threadgroup float gs_sh[32], us_sh[32];
    if (lane == 0) { gs_sh[sgid] = acc_g; us_sh[sgid] = acc_u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const uint nsg = (tcount + 31) / 32;
        float tg = 0.0f, tu = 0.0f;
        for (uint i = 0; i < nsg; ++i) { tg += gs_sh[i]; tu += us_sh[i]; }
        // Partial sums land in two halves of the scratch; the caller's
        // activation pass combines them once every part has added.
        const ulong base = ((ulong)seq * p.n_active + slot) * p.ffn_dim * 2;
        atomic_fetch_add_explicit(&acts[base + row], tg, memory_order_relaxed);
        atomic_fetch_add_explicit(&acts[base + p.ffn_dim + row], tu,
                                  memory_order_relaxed);
    }
}

kernel void moe_gate_up_batch(
    device const uchar* weights [[buffer(0)]],
    device const half*  x       [[buffer(1)]],
    device const uint*  sel     [[buffer(2)]],
    device half*        acts    [[buffer(3)]],
    constant OffMoe&    p       [[buffer(4)]],
    constant uint&      batch   [[buffer(5)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    const uint row = gid.x, slot = gid.y, seq = gid.z;
    if (row >= p.ffn_dim || slot >= p.n_active || seq >= batch) return;

    const uint expert = sel[(ulong)seq * p.n_active + slot];
    const uint tid = tid3.x, tcount = tpg.x;
    const uint words_per_row = p.d_model >> 3;
    const uint quads = words_per_row >> 2;
    const uint groups_per_row = p.d_model / p.group_size;
    const uint words_per_group = p.group_size >> 3;

    const ulong wrow = (ulong)expert * p.e_rows + row;
    device const uint4* wg = (device const uint4*)(weights + p.gw) + wrow*quads;
    device const uint4* wu = (device const uint4*)(weights + p.uw) + wrow*quads;
    device const half* sg = (device const half*)(weights + p.gs) + wrow*groups_per_row;
    device const half* bg = (device const half*)(weights + p.gb) + wrow*groups_per_row;
    device const half* su = (device const half*)(weights + p.us) + wrow*groups_per_row;
    device const half* bu = (device const half*)(weights + p.ub) + wrow*groups_per_row;
    device const half* xs = x + (ulong)seq * p.d_model;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint q = tid; q < quads; q += tcount) {
        const uint4 pg = wg[q];
        const uint4 pu = wu[q];
        const uint vbase = q << 2;
        for (uint j = 0; j < 4; ++j) {
            const uint v = vbase + j;
            const uint g = v / words_per_group;
            device const half* xp = xs + (v << 3);
            const uint gw_ = (j==0)?pg.x:(j==1)?pg.y:(j==2)?pg.z:pg.w;
            const uint uw_ = (j==0)?pu.x:(j==1)?pu.y:(j==2)?pu.z:pu.w;
            acc_g += q4_dot8_off(gw_, xp, float(sg[g]), float(bg[g]));
            acc_u += q4_dot8_off(uw_, xp, float(su[g]), float(bu[g]));
        }
    }

    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    threadgroup float gs_sh[32], us_sh[32];
    if (lane == 0) { gs_sh[sgid] = acc_g; us_sh[sgid] = acc_u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const uint nsg = (tcount + 31) / 32;
        float tg = 0.0f, tu = 0.0f;
        for (uint i = 0; i < nsg; ++i) { tg += gs_sh[i]; tu += us_sh[i]; }
        acts[((ulong)seq * p.n_active + slot) * p.ffn_dim + row] =
            half(ffn_act(tg, p.gelu) * tu);
    }
}

kernel void moe_down_batch(
    device const uchar* weights [[buffer(0)]],
    device const half*  acts    [[buffer(1)]],
    device const uint*  sel     [[buffer(2)]],
    device float*       parts   [[buffer(3)]],
    constant OffMoe&    p       [[buffer(4)]],
    constant uint&      batch   [[buffer(5)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    const uint row = gid.x, slot = gid.y, seq = gid.z;
    if (row >= p.d_model || slot >= p.n_active || seq >= batch) return;

    const uint expert = sel[(ulong)seq * p.n_active + slot];
    const uint tid = tid3.x, tcount = tpg.x;
    const uint words_per_row = p.ffn_dim >> 3;
    const uint quads = words_per_row >> 2;
    const uint groups_per_row = p.ffn_dim / p.group_size;
    const uint words_per_group = p.group_size >> 3;

    const ulong wrow = (ulong)expert * p.d_rows + row;
    device const uint4* wd = (device const uint4*)(weights + p.dw) + wrow*quads;
    device const half* sd = (device const half*)(weights + p.ds) + wrow*groups_per_row;
    device const half* bd = (device const half*)(weights + p.db) + wrow*groups_per_row;
    device const half* as_ =
        acts + ((ulong)seq * p.n_active + slot) * p.ffn_dim;

    float acc = 0.0f;
    for (uint q = tid; q < quads; q += tcount) {
        const uint4 pd = wd[q];
        const uint vbase = q << 2;
        for (uint j = 0; j < 4; ++j) {
            const uint v = vbase + j;
            const uint g = v / words_per_group;
            const uint dw_ = (j==0)?pd.x:(j==1)?pd.y:(j==2)?pd.z:pd.w;
            acc += q4_dot8_off(dw_, as_ + (v << 3), float(sd[g]), float(bd[g]));
        }
    }

    acc = simd_sum(acc);
    threadgroup float sh[32];
    if (lane == 0) sh[sgid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const uint nsg = (tcount + 31) / 32;
        float t = 0.0f;
        for (uint i = 0; i < nsg; ++i) t += sh[i];
        parts[((ulong)seq * p.n_active + slot) * p.d_model + row] = t;
    }
}

// Weighted sum of each sequence's expert partials into its residual.
kernel void moe_reduce_batch(device const float* partials [[buffer(0)]],
                             device const float* wts      [[buffer(1)]],
                             device half* residual        [[buffer(2)]],
                             constant uint& d_model       [[buffer(3)]],
                             constant uint& n_active      [[buffer(4)]],
                             constant uint& batch         [[buffer(5)]],
                             uint3 gid [[thread_position_in_grid]])
{
    const uint row = gid.x, seq = gid.y;
    if (row >= d_model || seq >= batch) return;
    float total = 0.0f;
    for (uint s = 0; s < n_active; ++s) {
        total += wts[(ulong)seq * n_active + s]
               * partials[((ulong)seq * n_active + s) * d_model + row];
    }
    const ulong o = (ulong)seq * d_model + row;
    residual[o] = half(float(residual[o]) + total);
}

// Top-k router across a batch: one threadgroup per sequence.
kernel void router_topk_batch(device const float* logits [[buffer(0)]],
                              device uint* sel           [[buffer(1)]],
                              device float* selw         [[buffer(2)]],
                              constant uint& n_experts   [[buffer(3)]],
                              constant uint& k           [[buffer(4)]],
                              constant uint& norm_topk   [[buffer(5)]],
                              constant uint& batch       [[buffer(6)]],
                              uint3 gid  [[threadgroup_position_in_grid]],
                              uint3 tid3 [[thread_position_in_threadgroup]],
                              uint3 tpg  [[threads_per_threadgroup]])
{
    const uint seq = gid.x;
    if (seq >= batch) return;
    const uint tid = tid3.x, nt = tpg.x;
    device const float* ls = logits + (ulong)seq * n_experts;

    // Softmax over ALL experts, then top-k of the probabilities. The
    // weight is softmax(logits)[expert], not exp(logit): the
    // normalisation runs over every expert, including unselected ones.
    // The reduction order must match `router_topk` in decode.rs: thread 0
    // folds the partials in index order, NOT a pairwise tree.
    //
    // Both orders are correct and they do not give the same float. The
    // tree version differed from the sequential one in the low bits of
    // the softmax denominator, which moved every expert weight by ~1 ULP
    // -- 2 of 2048 residual elements at layer 0, 399 by layer 1, and a
    // different token by layer 16. The experts chosen were identical
    // throughout, so this never looked like a routing bug.
    threadgroup float sh_max[64];
    threadgroup float sh_sum[64];
    threadgroup float maxl_sh;
    threadgroup float denom_sh;

    float m = -INFINITY;
    for (uint i = tid; i < n_experts; i += nt) m = max(m, ls[i]);
    sh_max[min(tid, 63u)] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mm = -INFINITY;
        for (uint i = 0; i < min(nt, 64u); ++i) mm = max(mm, sh_max[i]);
        maxl_sh = mm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = maxl_sh;

    float e = 0.0f;
    for (uint i = tid; i < n_experts; i += nt) e += exp(ls[i] - mx);
    sh_sum[min(tid, 63u)] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float dsum = 0.0f;
        for (uint i = 0; i < min(nt, 64u); ++i) dsum += sh_sum[i];
        denom_sh = dsum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sum = denom_sh;

    // Serial top-k on one thread: k is 2-8 and n_experts 64-128, so a
    // parallel selection costs more in barriers than it saves.
    if (tid == 0) {
        device uint* s_out = sel + (ulong)seq * k;
        device float* w_out = selw + (ulong)seq * k;
        float wsum = 0.0f;
        for (uint j = 0; j < k; ++j) {
            float best = -INFINITY;
            uint arg = 0;
            for (uint i = 0; i < n_experts; ++i) {
                bool taken = false;
                for (uint t = 0; t < j; ++t) if (s_out[t] == i) taken = true;
                if (!taken && ls[i] > best) { best = ls[i]; arg = i; }
            }
            s_out[j] = arg;
            w_out[j] = exp(best - mx) / sum;
            wsum += w_out[j];
        }
        // OLMoE sets norm_topk_prob = false, so the selected weights
        // are used as-is and sum to ~0.999. Qwen3 sets it true.
        if (norm_topk && wsum > 0.0f) {
            for (uint j = 0; j < k; ++j) w_out[j] /= wsum;
        }
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;

    /// Every batched shader must compile, and every kernel named here
    /// must exist in it.
    ///
    /// Shader sources are Rust string constants, so `cargo build` says
    /// nothing about them: a typo in MSL is a runtime failure at the
    /// first `pipeline()` call, which on a serving path means the error
    /// surfaces under load rather than at startup. This compiles all
    /// three and looks up every kernel by name.
    #[test]
    fn batched_shaders_compile() {
        let Ok(d) = Device::new() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        for (src, names) in [
            (
                BATCHED_SRC,
                &[
                    "rmsnorm_batch",
                    "accum_rmsnorm_batch",
                    "norm_then_accum_batch",
                    "rmsnorm_heads_batch",
                    "embed_lookup_batch",
                    "embed_lookup_f16_batch",
                    "scale_embed_batch",
                    "rope_batch",
                    "kv_append_batch",
                    "softcap_logits_batch",
                    "argmax_batch",
                ][..],
            ),
            (
                BATCHED_MATMUL_SRC,
                &[
                    "q4_matvec_batch",
                    "q4_matvec_splitk",
                    "zero_f32",
                    "q4_qkv_fused_mtl",
                    "q4_matvec_rows4",
                    "q4_dequantise_mtl",
                    "q4_gemm_sg",
                    "ffn_act_mul_sg",
                    "cast_f32_f16_batch",
                    "paged_attention_batch",
                    "paged_attention_lane",
                    "paged_attention_chunked",
                    "attention_merge_batch",
                ][..],
            ),
            (
                BATCHED_MOE_SRC,
                &[
                    "moe_gate_up_batch",
                    "moe_gate_up_splitk",
                    "moe_act_combine",
                    "moe_down_batch",
                    "moe_reduce_batch",
                    "router_topk_batch",
                ][..],
            ),
        ] {
            let lib = d
                .compile(src)
                .unwrap_or_else(|e| panic!("shader failed to compile: {e}"));
            for n in names {
                d.pipeline(&lib, n)
                    .unwrap_or_else(|e| panic!("kernel {n} missing: {e}"));
            }
        }
    }
}
