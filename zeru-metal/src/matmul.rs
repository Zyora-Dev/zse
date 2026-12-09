//! 4-bit quantised matmul for MoE expert weights.
//!
//! Decode is batch-1: one token vector against one expert's matrices. Each
//! weight is read once and used for a single multiply-add, so arithmetic
//! intensity is ~0.5 FLOP/byte and the kernel is entirely memory-bound.
//! Every design choice here is about moving bytes, not doing maths.
//!
//! Format: weights packed two nibbles per byte, with one f16 scale per
//! group of `group_size` consecutive weights along the input dimension.
//! Values are stored biased by 8, so the dequantised weight is
//! `(nibble - 8) * scale`. That is the same convention llama.cpp's Q4_0 and
//! MLX's 4-bit use, which matters for importing existing checkpoints.
//!
//! Measured ceiling on M5: 128.7 GB/s streaming the same byte volume.
//! One token through Qwen3-30B-A3B's active experts reads 962 MB, so
//! 7.4 ms/token is the floor for expert compute at full bandwidth.

pub const Q4_MATMUL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Q4Params {
    uint n_rows;      // output dimension
    uint n_cols;      // input dimension (must be a multiple of group_size)
    uint group_size;  // weights per scale, typically 64
};

// One threadgroup per output row; threads split the input dimension and
// reduce via simdgroup. Row-per-group keeps the reduction cheap and the
// weight reads perfectly coalesced within a row.
//
// Weights: [n_rows][n_cols/2] bytes, nibble-packed, low nibble first.
// Scales:  [n_rows][n_cols/group_size] halves.
kernel void q4_matvec(
    device const uchar* w      [[buffer(0)]],
    device const half*  scales [[buffer(1)]],
    device const half*  x      [[buffer(2)]],
    device float*       out    [[buffer(3)]],
    constant Q4Params&  p      [[buffer(4)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]],
    uint  simd_lane [[thread_index_in_simdgroup]],
    uint  simd_id   [[simdgroup_index_in_threadgroup]])
{
    const uint row = gid.x;
    if (row >= p.n_rows) return;

    const uint tid    = tid3.x;
    const uint tcount = tpg.x;

    // Each byte holds two weights, so walk the row in uchar4 units:
    // 4 bytes = 8 weights per load.
    const uint bytes_per_row = p.n_cols >> 1;
    const uint vec_per_row   = bytes_per_row >> 2;   // uchar4 count
    device const uchar4* wv  = (device const uchar4*)(w + row * bytes_per_row);
    device const half*   sc  = scales + row * (p.n_cols / p.group_size);

    // Weights per uchar4 load.
    const uint w_per_vec = 8;
    // How many vector loads fall under one scale.
    const uint vecs_per_group = p.group_size / w_per_vec;

    float acc = 0.0f;
    for (uint v = tid; v < vec_per_row; v += tcount) {
        const uchar4 packed = wv[v];
        const float s = float(sc[v / vecs_per_group]);

        // Input offset for this vector: 8 weights starting here.
        const uint xo = v * w_per_vec;
        device const half4* x4 = (device const half4*)(x + xo);
        const float4 xa = float4(x4[0]);
        const float4 xb = float4(x4[1]);

        // Unpack: low nibble is the even-indexed weight, high nibble odd.
        // Bias of 8 recentres the unsigned nibble to [-8, 7].
        float4 wa, wb;
        wa.x = float(packed.x & 0x0F) - 8.0f;
        wa.y = float(packed.x >> 4)   - 8.0f;
        wa.z = float(packed.y & 0x0F) - 8.0f;
        wa.w = float(packed.y >> 4)   - 8.0f;
        wb.x = float(packed.z & 0x0F) - 8.0f;
        wb.y = float(packed.z >> 4)   - 8.0f;
        wb.z = float(packed.w & 0x0F) - 8.0f;
        wb.w = float(packed.w >> 4)   - 8.0f;

        acc += s * (dot(wa, xa) + dot(wb, xb));
    }

    // Reduce within each simdgroup, then across simdgroups.
    acc = simd_sum(acc);

    threadgroup float partial[32];
    if (simd_lane == 0) partial[simd_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        const uint n_simd = (tcount + 31) / 32;
        float total = 0.0f;
        for (uint i = 0; i < n_simd; ++i) total += partial[i];
        out[row] = total;
    }
}
"#;

/// Threads per threadgroup that measured fastest for this kernel.
///
/// Measured on M5, Qwen3-30B expert shape (768 rows x 2048 cols, group 64):
///
///   32 threads   89.1 GB/s   69% of roofline   <- best
///   64 threads   86.8 GB/s   67%
///   128 threads  79.6 GB/s   62%
///   256 threads  64.9 GB/s   50%
///
/// Small groups win because one threadgroup handles one output row: with
/// 2048 columns there are only 256 uchar4 loads to share, so extra threads
/// add reduction cost without adding parallelism. The 768 rows already
/// provide plenty of threadgroups to fill the GPU.
pub const BEST_THREADS_PER_GROUP: usize = 32;

/// MLX/affine 4-bit matvec.
///
/// MLX (and therefore every mlx-community checkpoint) uses an ASYMMETRIC
/// scheme that differs from the symmetric Q4_0 convention above:
///
///   MLX:   value = nibble * scale + bias        (nibble in [0,15])
///   Q4_0:  value = (nibble - 8) * scale         (no bias)
///
/// MLX also packs 8 nibbles into a u32, little-endian (nibble i occupies
/// bits 4i..4i+4), rather than 2 per byte.
///
/// Verified against mx.dequantize on OLMoE-1B-7B-4bit: nibbles
/// [12,7,5,12,...] with scale -0.005234, bias 0.047119 give
/// [-0.01569, 0.01048, 0.02095, ...], matching exactly.
///
/// Loading a checkpoint with the wrong formula produces plausible-looking
/// numbers rather than an error, so this is kept as a separate kernel with
/// its own tests instead of a flag on the existing one.
pub const Q4_MLX_MATMUL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Q4MlxParams {
    uint n_rows;
    uint n_cols;
    uint group_size;
};

kernel void q4_mlx_matvec(
    device const uint*  w      [[buffer(0)]],  // [n_rows][n_cols/8]
    device const half*  scales [[buffer(1)]],  // [n_rows][n_cols/group]
    device const half*  biases [[buffer(2)]],  // [n_rows][n_cols/group]
    device const half*  x      [[buffer(3)]],
    device float*       out    [[buffer(4)]],
    constant Q4MlxParams& p    [[buffer(5)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    const uint row = gid.x;
    if (row >= p.n_rows) return;

    const uint tid = tid3.x, tcount = tpg.x;
    const uint words_per_row = p.n_cols >> 3;      // 8 nibbles per u32
    const uint groups_per_row = p.n_cols / p.group_size;
    const uint words_per_group = p.group_size >> 3;

    device const uint* wr = w + row * words_per_row;
    device const half* sc = scales + row * groups_per_row;
    device const half* bi = biases + row * groups_per_row;

    float acc = 0.0f;
    for (uint v = tid; v < words_per_row; v += tcount) {
        const uint packed = wr[v];
        const uint g = v / words_per_group;
        const float s = float(sc[g]);
        const float b = float(bi[g]);

        device const half4* x4 = (device const half4*)(x + (v << 3));
        const float4 xa = float4(x4[0]);
        const float4 xb = float4(x4[1]);

        // Nibble i lives in bits 4i..4i+4, little-endian.
        float4 na, nb;
        na.x = float((packed >>  0) & 0xF);
        na.y = float((packed >>  4) & 0xF);
        na.z = float((packed >>  8) & 0xF);
        na.w = float((packed >> 12) & 0xF);
        nb.x = float((packed >> 16) & 0xF);
        nb.y = float((packed >> 20) & 0xF);
        nb.z = float((packed >> 24) & 0xF);
        nb.w = float((packed >> 28) & 0xF);

        // sum((n*s + b) * x) = s*sum(n*x) + b*sum(x)
        const float nx = dot(na, xa) + dot(nb, xb);
        const float sx = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
        acc += s * nx + b * sx;
    }

    acc = simd_sum(acc);
    threadgroup float partial[32];
    if (lane == 0) partial[sgid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total = 0.0f;
        const uint nsg = (tcount + 31) / 32;
        for (uint i = 0; i < nsg; ++i) total += partial[i];
        out[row] = total;
    }
}
"#;

/// Fused MoE expert kernel.
///
/// The naive version dispatched 5 kernels per expert (gate, up, swiglu,
/// down, accumulate) = 40 per layer = 640 per token for 16 layers. Measured
/// at 0.045 ms of fixed cost each, that is 28.5 ms/token of pure overhead
/// against 5.1 ms of actual data movement.
///
/// This kernel does one output row across ALL selected experts, reading the
/// router's choice from a GPU buffer so nothing returns to the CPU. The
/// gate/up/swiglu/down chain for one row becomes a single dispatch per
/// stage, so a layer costs 3 dispatches instead of 40.
///
/// Expert e's weights live at row offset e * n_rows within the stacked
/// buffer, which is how the checkpoint is laid out once experts are
/// concatenated.
pub const MOE_FUSED_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct MoeParams {
    uint d_model;
    uint ffn_dim;
    uint group_size;
    uint n_active;
};

// Stage 1: for each selected expert, compute silu(gate(x)) * up(x) into
// `acts[expert_slot][ffn_dim]`. One threadgroup per (slot, row).
kernel void moe_gate_up(
    device const uint* w_gate   [[buffer(0)]],
    device const half* s_gate   [[buffer(1)]],
    device const half* b_gate   [[buffer(2)]],
    device const uint* w_up     [[buffer(3)]],
    device const half* s_up     [[buffer(4)]],
    device const half* b_up     [[buffer(5)]],
    device const half* x        [[buffer(6)]],
    device const uint* sel      [[buffer(7)]],
    device half* acts           [[buffer(8)]],
    constant MoeParams& p       [[buffer(9)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    const uint row  = gid.x;
    const uint slot = gid.y;
    if (row >= p.ffn_dim || slot >= p.n_active) return;

    const uint expert = sel[slot];
    const uint tid = tid3.x, tcount = tpg.x;
    const uint words_per_row = p.d_model >> 3;
    const uint groups_per_row = p.d_model / p.group_size;
    const uint words_per_group = p.group_size >> 3;

    // Expert e starts at row e * ffn_dim in the stacked weight buffer.
    const uint wrow = expert * p.ffn_dim + row;
    device const uint* wg = w_gate + wrow * words_per_row;
    device const uint* wu = w_up   + wrow * words_per_row;
    device const half* sg = s_gate + wrow * groups_per_row;
    device const half* bg = b_gate + wrow * groups_per_row;
    device const half* su = s_up   + wrow * groups_per_row;
    device const half* bu = b_up   + wrow * groups_per_row;

    // uint4 loads: 16 bytes per instruction instead of 4, so 32 nibbles
    // (one full group at group_size=64 is 2 of these) move per load.
    device const uint4* wg4 = (device const uint4*)wg;
    device const uint4* wu4 = (device const uint4*)wu;
    const uint quads_per_row = words_per_row >> 2;

    // Manual unrolling by 2 was tried and measured SLOWER (135 vs 164 GB/s):
    // the compiler already schedules these loads well, and the extra
    // branching for the odd-length tail cost more than the unroll saved.
    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint q = tid; q < quads_per_row; q += tcount) {
        const uint4 pg4 = wg4[q];
        const uint4 pu4 = wu4[q];
        const uint vbase = q << 2;

        // Each u32 in the quad covers 8 weights; the scale group may change
        // between them when group_size < 32, so index per word.
        for (uint j = 0; j < 4; ++j) {
            const uint v = vbase + j;
            const uint g = v / words_per_group;
            device const half4* x4 = (device const half4*)(x + (v << 3));
            const float4 xa = float4(x4[0]);
            const float4 xb = float4(x4[1]);
            const float sx = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);

            const uint pg_ = (j == 0) ? pg4.x : (j == 1) ? pg4.y
                           : (j == 2) ? pg4.z : pg4.w;
            float4 na, nb;
            na.x = float((pg_ >>  0) & 0xF); na.y = float((pg_ >>  4) & 0xF);
            na.z = float((pg_ >>  8) & 0xF); na.w = float((pg_ >> 12) & 0xF);
            nb.x = float((pg_ >> 16) & 0xF); nb.y = float((pg_ >> 20) & 0xF);
            nb.z = float((pg_ >> 24) & 0xF); nb.w = float((pg_ >> 28) & 0xF);
            acc_g += float(sg[g]) * (dot(na, xa) + dot(nb, xb)) + float(bg[g]) * sx;

            const uint pu_ = (j == 0) ? pu4.x : (j == 1) ? pu4.y
                           : (j == 2) ? pu4.z : pu4.w;
            na.x = float((pu_ >>  0) & 0xF); na.y = float((pu_ >>  4) & 0xF);
            na.z = float((pu_ >>  8) & 0xF); na.w = float((pu_ >> 12) & 0xF);
            nb.x = float((pu_ >> 16) & 0xF); nb.y = float((pu_ >> 20) & 0xF);
            nb.z = float((pu_ >> 24) & 0xF); nb.w = float((pu_ >> 28) & 0xF);
            acc_u += float(su[g]) * (dot(na, xa) + dot(nb, xb)) + float(bu[g]) * sx;
        }
    }

    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);

    threadgroup float pg_sh[32], pu_sh[32];
    if (lane == 0) { pg_sh[sgid] = acc_g; pu_sh[sgid] = acc_u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float tg = 0.0f, tu = 0.0f;
        const uint nsg = (tcount + 31) / 32;
        for (uint i = 0; i < nsg; ++i) { tg += pg_sh[i]; tu += pu_sh[i]; }
        // SwiGLU fused in: silu(gate) * up.
        acts[slot * p.ffn_dim + row] = half((tg / (1.0f + exp(-tg))) * tu);
    }
}

// Stage 2: down-projection. One threadgroup per (row, expert), writing a
// partial into `partials[expert][row]`. Parallel across experts rather than
// looping over them, because the loop version held a threadgroup barrier
// inside the loop and serialised all 8.
kernel void moe_down(
    device const uint* w_down [[buffer(0)]],
    device const half* s_down [[buffer(1)]],
    device const half* b_down [[buffer(2)]],
    device const half* acts   [[buffer(3)]],
    device const uint* sel    [[buffer(4)]],
    device float* partials    [[buffer(5)]],
    constant MoeParams& p     [[buffer(6)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    // Two output rows per threadgroup. A down row is ffn_dim/2 bytes of
    // weights (576 with ffn 1024) against gate_up's 1152, so a one-row
    // group had half the sequential run and measured 118 GB/s against
    // gate_up's 164. Pairing rows doubles the run; the two rows are
    // adjacent in memory, so the reads stay contiguous.
    const uint row0 = gid.x << 1;
    const uint slot = gid.y;
    if (row0 >= p.d_model || slot >= p.n_active) return;
    const bool have_row1 = (row0 + 1) < p.d_model;

    const uint expert = sel[slot];
    const uint tid = tid3.x, tcount = tpg.x;
    const uint words_per_row = p.ffn_dim >> 3;
    const uint groups_per_row = p.ffn_dim / p.group_size;
    const uint words_per_group = p.group_size >> 3;

    const uint wrow = expert * p.d_model + row0;
    device const uint* wd = w_down + wrow * words_per_row;
    device const half* sd = s_down + wrow * groups_per_row;
    device const half* bd = b_down + wrow * groups_per_row;
    device const uint* wd1 = wd + words_per_row;
    device const half* sd1 = sd + groups_per_row;
    device const half* bd1 = bd + groups_per_row;
    device const half* a  = acts + slot * p.ffn_dim;

    device const uint4* wd4  = (device const uint4*)wd;
    device const uint4* wd41 = (device const uint4*)wd1;
    const uint quads_per_row = words_per_row >> 2;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint q = tid; q < quads_per_row; q += tcount) {
        const uint4 pk4  = wd4[q];
        const uint4 pk41 = have_row1 ? wd41[q] : uint4(0);
        const uint vbase = q << 2;
        for (uint j = 0; j < 4; ++j) {
            const uint v = vbase + j;
            const uint g = v / words_per_group;
            device const half4* a4 = (device const half4*)(a + (v << 3));
            const float4 xa = float4(a4[0]);
            const float4 xb = float4(a4[1]);
            const float sx = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);

            const uint pk = (j == 0) ? pk4.x : (j == 1) ? pk4.y
                          : (j == 2) ? pk4.z : pk4.w;
            float4 na, nb;
            na.x = float((pk >>  0) & 0xF); na.y = float((pk >>  4) & 0xF);
            na.z = float((pk >>  8) & 0xF); na.w = float((pk >> 12) & 0xF);
            nb.x = float((pk >> 16) & 0xF); nb.y = float((pk >> 20) & 0xF);
            nb.z = float((pk >> 24) & 0xF); nb.w = float((pk >> 28) & 0xF);
            acc0 += float(sd[g]) * (dot(na, xa) + dot(nb, xb)) + float(bd[g]) * sx;

            if (have_row1) {
                const uint pk1 = (j == 0) ? pk41.x : (j == 1) ? pk41.y
                               : (j == 2) ? pk41.z : pk41.w;
                na.x = float((pk1 >>  0) & 0xF); na.y = float((pk1 >>  4) & 0xF);
                na.z = float((pk1 >>  8) & 0xF); na.w = float((pk1 >> 12) & 0xF);
                nb.x = float((pk1 >> 16) & 0xF); nb.y = float((pk1 >> 20) & 0xF);
                nb.z = float((pk1 >> 24) & 0xF); nb.w = float((pk1 >> 28) & 0xF);
                acc1 += float(sd1[g]) * (dot(na, xa) + dot(nb, xb)) + float(bd1[g]) * sx;
            }
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);

    threadgroup float sh0[32], sh1[32];
    if (lane == 0) { sh0[sgid] = acc0; sh1[sgid] = acc1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f;
        const uint nsg = (tcount + 31) / 32;
        for (uint i = 0; i < nsg; ++i) { t0 += sh0[i]; t1 += sh1[i]; }
        partials[slot * p.d_model + row0] = t0;
        if (have_row1) partials[slot * p.d_model + row0 + 1] = t1;
    }
}

// Stage 3: weighted sum of the partials into the residual stream.
// Trivial compared to the matmuls, but it must be a separate dispatch so
// every partial is visible.
kernel void moe_reduce(
    device const float* partials [[buffer(0)]],
    device const float* wts      [[buffer(1)]],
    device half* residual        [[buffer(2)]],
    constant MoeParams& p        [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint row = gid.x;
    if (row >= p.d_model) return;
    float total = 0.0f;
    for (uint s = 0; s < p.n_active; ++s) {
        total += wts[s] * partials[s * p.d_model + row];
    }
    residual[row] = half(float(residual[row]) + total);
}
"#;

/// Slot-indexed MoE kernels, reading from the expert cache arena.
///
/// The stacked kernels above index expert `e` at row `e * n_rows` in a
/// buffer holding every expert. These instead read from a cache arena of
/// `slots_per_layer` fixed-size blocks, where each block holds one expert's
/// gate/up/down weights packed contiguously. Which expert occupies which
/// slot is decided on the CPU by `SlotMap` and passed in `slots`.
///
/// That indirection is what lets a model larger than memory run: only the
/// resident slots exist in the arena, and misses are filled by `pread`
/// before the dispatch.
pub const MOE_SLOTS_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct MoeSlotParams {
    uint d_model;
    uint ffn_dim;
    uint group_size;
    uint n_active;
    uint slot_stride;      // bytes between slots in the arena
    uint slots_per_layer;
    uint off_gate_w;       // byte offsets within one slot's block
    uint off_gate_s;
    uint off_up_w;
    uint off_up_s;
    uint off_down_w;
    uint off_down_s;
    uint gate_sb;          // element counts for scales (biases follow)
    uint up_sb;
    uint down_sb;
};

kernel void moe_gate_up_slots(
    device const uchar* arena [[buffer(0)]],
    device const half*  x     [[buffer(1)]],
    device const uint*  slots [[buffer(2)]],
    device half*        acts  [[buffer(3)]],
    constant MoeSlotParams& p [[buffer(4)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    const uint row  = gid.x;
    const uint slot_i = gid.y;
    if (row >= p.ffn_dim || slot_i >= p.n_active) return;

    const uint tid = tid3.x, tcount = tpg.x;
    const uint words_per_row = p.d_model >> 3;
    const uint groups_per_row = p.d_model / p.group_size;
    const uint words_per_group = p.group_size >> 3;

    device const uchar* blk = arena + (ulong)slots[slot_i] * p.slot_stride;
    device const uint* wg = (device const uint*)(blk + p.off_gate_w) + row*words_per_row;
    device const uint* wu = (device const uint*)(blk + p.off_up_w)   + row*words_per_row;
    device const half* sg = (device const half*)(blk + p.off_gate_s) + row*groups_per_row;
    device const half* bg = (device const half*)(blk + p.off_gate_s) + p.gate_sb + row*groups_per_row;
    device const half* su = (device const half*)(blk + p.off_up_s)   + row*groups_per_row;
    device const half* bu = (device const half*)(blk + p.off_up_s)   + p.up_sb + row*groups_per_row;

    device const uint4* wg4 = (device const uint4*)wg;
    device const uint4* wu4 = (device const uint4*)wu;
    const uint quads = words_per_row >> 2;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint q = tid; q < quads; q += tcount) {
        const uint4 pg4 = wg4[q];
        const uint4 pu4 = wu4[q];
        const uint vbase = q << 2;
        for (uint j = 0; j < 4; ++j) {
            const uint v = vbase + j;
            const uint g = v / words_per_group;
            device const half4* x4 = (device const half4*)(x + (v << 3));
            const float4 xa = float4(x4[0]);
            const float4 xb = float4(x4[1]);
            const float sx = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);

            const uint pgw = (j==0)?pg4.x:(j==1)?pg4.y:(j==2)?pg4.z:pg4.w;
            float4 na, nb;
            na.x=float((pgw>>0)&0xF);  na.y=float((pgw>>4)&0xF);
            na.z=float((pgw>>8)&0xF);  na.w=float((pgw>>12)&0xF);
            nb.x=float((pgw>>16)&0xF); nb.y=float((pgw>>20)&0xF);
            nb.z=float((pgw>>24)&0xF); nb.w=float((pgw>>28)&0xF);
            acc_g += float(sg[g])*(dot(na,xa)+dot(nb,xb)) + float(bg[g])*sx;

            const uint puw = (j==0)?pu4.x:(j==1)?pu4.y:(j==2)?pu4.z:pu4.w;
            na.x=float((puw>>0)&0xF);  na.y=float((puw>>4)&0xF);
            na.z=float((puw>>8)&0xF);  na.w=float((puw>>12)&0xF);
            nb.x=float((puw>>16)&0xF); nb.y=float((puw>>20)&0xF);
            nb.z=float((puw>>24)&0xF); nb.w=float((puw>>28)&0xF);
            acc_u += float(su[g])*(dot(na,xa)+dot(nb,xb)) + float(bu[g])*sx;
        }
    }

    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    threadgroup float pg_sh[32], pu_sh[32];
    if (lane == 0) { pg_sh[sgid] = acc_g; pu_sh[sgid] = acc_u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tg = 0.0f, tu = 0.0f;
        const uint nsg = (tcount + 31) / 32;
        for (uint i = 0; i < nsg; ++i) { tg += pg_sh[i]; tu += pu_sh[i]; }
        acts[slot_i * p.ffn_dim + row] = half((tg / (1.0f + exp(-tg))) * tu);
    }
}

kernel void moe_down_slots(
    device const uchar* arena [[buffer(0)]],
    device const half*  acts  [[buffer(1)]],
    device const uint*  slots [[buffer(2)]],
    device float*       parts [[buffer(3)]],
    constant MoeSlotParams& p [[buffer(4)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = gid.x << 1;
    const uint slot_i = gid.y;
    if (row0 >= p.d_model || slot_i >= p.n_active) return;
    const bool have1 = (row0 + 1) < p.d_model;

    const uint tid = tid3.x, tcount = tpg.x;
    const uint words_per_row = p.ffn_dim >> 3;
    const uint groups_per_row = p.ffn_dim / p.group_size;
    const uint words_per_group = p.group_size >> 3;

    device const uchar* blk = arena + (ulong)slots[slot_i] * p.slot_stride;
    device const uint* wd = (device const uint*)(blk + p.off_down_w) + row0*words_per_row;
    device const half* sd = (device const half*)(blk + p.off_down_s) + row0*groups_per_row;
    device const half* bd = (device const half*)(blk + p.off_down_s) + p.down_sb + row0*groups_per_row;
    device const uint* wd1 = wd + words_per_row;
    device const half* sd1 = sd + groups_per_row;
    device const half* bd1 = bd + groups_per_row;
    device const half* a = acts + slot_i * p.ffn_dim;

    device const uint4* wd4  = (device const uint4*)wd;
    device const uint4* wd41 = (device const uint4*)wd1;
    const uint quads = words_per_row >> 2;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint q = tid; q < quads; q += tcount) {
        const uint4 k4  = wd4[q];
        const uint4 k41 = have1 ? wd41[q] : uint4(0);
        const uint vbase = q << 2;
        for (uint j = 0; j < 4; ++j) {
            const uint v = vbase + j;
            const uint g = v / words_per_group;
            device const half4* a4 = (device const half4*)(a + (v << 3));
            const float4 xa = float4(a4[0]);
            const float4 xb = float4(a4[1]);
            const float sx = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);

            const uint kw = (j==0)?k4.x:(j==1)?k4.y:(j==2)?k4.z:k4.w;
            float4 na, nb;
            na.x=float((kw>>0)&0xF);  na.y=float((kw>>4)&0xF);
            na.z=float((kw>>8)&0xF);  na.w=float((kw>>12)&0xF);
            nb.x=float((kw>>16)&0xF); nb.y=float((kw>>20)&0xF);
            nb.z=float((kw>>24)&0xF); nb.w=float((kw>>28)&0xF);
            acc0 += float(sd[g])*(dot(na,xa)+dot(nb,xb)) + float(bd[g])*sx;

            if (have1) {
                const uint k1 = (j==0)?k41.x:(j==1)?k41.y:(j==2)?k41.z:k41.w;
                na.x=float((k1>>0)&0xF);  na.y=float((k1>>4)&0xF);
                na.z=float((k1>>8)&0xF);  na.w=float((k1>>12)&0xF);
                nb.x=float((k1>>16)&0xF); nb.y=float((k1>>20)&0xF);
                nb.z=float((k1>>24)&0xF); nb.w=float((k1>>28)&0xF);
                acc1 += float(sd1[g])*(dot(na,xa)+dot(nb,xb)) + float(bd1[g])*sx;
            }
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    threadgroup float sh0[32], sh1[32];
    if (lane == 0) { sh0[sgid] = acc0; sh1[sgid] = acc1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f;
        const uint nsg = (tcount + 31) / 32;
        for (uint i = 0; i < nsg; ++i) { t0 += sh0[i]; t1 += sh1[i]; }
        parts[slot_i * p.d_model + row0] = t0;
        if (have1) parts[slot_i * p.d_model + row0 + 1] = t1;
    }
}
"#;

/// Must match `MoeSlotParams` in the shader.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MoeSlotParams {
    pub d_model: u32,
    pub ffn_dim: u32,
    pub group_size: u32,
    pub n_active: u32,
    pub slot_stride: u32,
    pub slots_per_layer: u32,
    pub off_gate_w: u32,
    pub off_gate_s: u32,
    pub off_up_w: u32,
    pub off_up_s: u32,
    pub off_down_w: u32,
    pub off_down_s: u32,
    pub gate_sb: u32,
    pub up_sb: u32,
    pub down_sb: u32,
}

/// Must match `MoeParams` in the shader.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MoeParams {
    pub d_model: u32,
    pub ffn_dim: u32,
    pub group_size: u32,
    pub n_active: u32,
}

/// Must match `Q4MlxParams` in the shader.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4MlxParams {
    pub n_rows: u32,
    pub n_cols: u32,
    pub group_size: u32,
}

impl Q4MlxParams {
    pub fn new(n_rows: u32, n_cols: u32, group_size: u32) -> Result<Self, String> {
        if n_rows == 0 || n_cols == 0 {
            return Err("dimensions must be non-zero".into());
        }
        if group_size == 0 || !group_size.is_multiple_of(8) {
            return Err(format!("group_size {group_size} must be a multiple of 8"));
        }
        if !n_cols.is_multiple_of(group_size) {
            return Err(format!(
                "n_cols {n_cols} must be a multiple of group_size {group_size}"
            ));
        }
        if !n_cols.is_multiple_of(8) {
            return Err(format!(
                "n_cols {n_cols} must be a multiple of 8 \
(8 nibbles per u32 word)"
            ));
        }
        Ok(Q4MlxParams {
            n_rows,
            n_cols,
            group_size,
        })
    }
}

/// Dequantise MLX-format weights on the CPU. Reference for tests.
pub fn dequantize_mlx(
    words: &[u32],
    scales: &[u16],
    biases: &[u16],
    n_rows: usize,
    n_cols: usize,
    group: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_rows * n_cols];
    let words_per_row = n_cols / 8;
    let groups_per_row = n_cols / group;
    for r in 0..n_rows {
        for c in 0..n_cols {
            let word = words[r * words_per_row + c / 8];
            let nib = (word >> (4 * (c % 8))) & 0xF;
            let g = c / group;
            let s = f16_to_f32(scales[r * groups_per_row + g]);
            let b = f16_to_f32(biases[r * groups_per_row + g]);
            out[r * n_cols + c] = nib as f32 * s + b;
        }
    }
    out
}

/// Must match `Q4Params` in the shader.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4Params {
    pub n_rows: u32,
    pub n_cols: u32,
    pub group_size: u32,
}

impl Q4Params {
    pub fn new(n_rows: u32, n_cols: u32, group_size: u32) -> Result<Self, String> {
        if n_rows == 0 || n_cols == 0 {
            return Err("dimensions must be non-zero".into());
        }
        if group_size == 0 || !group_size.is_multiple_of(8) {
            return Err(format!(
                "group_size {group_size} must be a non-zero multiple of 8 \
(the kernel unpacks 8 weights per uchar4 load)"
            ));
        }
        if !n_cols.is_multiple_of(group_size) {
            return Err(format!(
                "n_cols {n_cols} must be a multiple of group_size {group_size}"
            ));
        }
        Ok(Q4Params {
            n_rows,
            n_cols,
            group_size,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.n_rows as usize * self.n_cols as usize / 2
    }

    pub fn scale_count(&self) -> usize {
        self.n_rows as usize * (self.n_cols / self.group_size) as usize
    }
}

/// Quantise f32 weights to the kernel's 4-bit format.
///
/// Symmetric, per-group: scale = max|w| / 7, value = round(w/scale) + 8,
/// clamped to [0, 15]. Returns (packed nibbles, f16 scale bits).
pub fn quantize_q4(
    weights: &[f32],
    n_rows: usize,
    n_cols: usize,
    group: usize,
) -> (Vec<u8>, Vec<u16>) {
    assert_eq!(weights.len(), n_rows * n_cols);
    assert_eq!(n_cols % group, 0);

    let mut packed = vec![0u8; n_rows * n_cols / 2];
    let mut scales = Vec::with_capacity(n_rows * (n_cols / group));

    for r in 0..n_rows {
        for g in 0..(n_cols / group) {
            let base = r * n_cols + g * group;
            let amax = weights[base..base + group]
                .iter()
                .fold(0.0f32, |m, &x| m.max(x.abs()));
            let scale = if amax > 0.0 { amax / 7.0 } else { 1.0 };
            scales.push(f32_to_f16(scale));

            for i in 0..group {
                let q = ((weights[base + i] / scale).round() as i32 + 8).clamp(0, 15) as u8;
                let idx = base + i;
                let byte = idx / 2;
                if idx.is_multiple_of(2) {
                    packed[byte] = (packed[byte] & 0xF0) | q;
                } else {
                    packed[byte] = (packed[byte] & 0x0F) | (q << 4);
                }
            }
        }
    }
    (packed, scales)
}

/// Dequantise back to f32. The inverse of `quantize_q4`, for reference
/// implementations and tests.
pub fn dequantize_q4(
    packed: &[u8],
    scales: &[u16],
    n_rows: usize,
    n_cols: usize,
    group: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_rows * n_cols];
    for r in 0..n_rows {
        for g in 0..(n_cols / group) {
            let s = f16_to_f32(scales[r * (n_cols / group) + g]);
            for i in 0..group {
                let idx = r * n_cols + g * group + i;
                let byte = packed[idx / 2];
                let nib = if idx.is_multiple_of(2) {
                    byte & 0x0F
                } else {
                    byte >> 4
                };
                out[idx] = (nib as f32 - 8.0) * s;
            }
        }
    }
    out
}

pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mut exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x7f_ffff;
    if exp <= 0 {
        // Subnormal or zero. The previous version flushed everything here
        // to signed zero, so no input could ever encode an f16 subnormal --
        // the encoding half of the decoding bug that made the embedding
        // read 340,000x too large (see BENCH.md).
        //
        // f16 subnormals have no implicit leading 1 and a fixed step of
        // 2^-24, so the mantissa is simply round(|x| / 2^-24), saturating
        // into the smallest normal when rounding carries past 0x3FF.
        let scaled = x.abs() * 16_777_216.0; // 2^24
        let m = scaled.round() as u32;
        if m == 0 {
            return sign;
        }
        if m > 0x3FF {
            // Rounded up into the smallest normal: exponent 1, mantissa 0.
            return sign | (1 << 10);
        }
        return sign | m as u16;
    }
    if exp >= 0x1f {
        return sign | 0x7c00;
    }
    let mut m = (mant >> 13) as u16;
    if (mant & 0x1000) != 0 && ((mant & 0x0fff) != 0 || (m & 1) != 0) {
        m += 1;
        if m == 0x400 {
            m = 0;
            exp += 1;
            if exp >= 0x1f {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((exp as u16) << 10) | m
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16: value = mant * 2^-24, with no implicit leading 1.
        //
        // The previous version normalised by shifting and then wrote the
        // exponent as (e + 127 + 15), a sign error that overshot by 2^30 --
        // f16 bits 32 (1.907e-06) came back as 512.0. It only showed up on
        // real checkpoint weights, where subnormals are common; every
        // synthetic test used normal-range values.
        //
        // Computing directly from the mantissa avoids the normalisation
        // loop and the chance to get its exponent wrong.
        let v = mant as f32 * (1.0 / 16_777_216.0); // 2^-24
        return if sign != 0 { -v } else { v };
    }
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

/// Offset-addressed kernels, for running a compiled artifact.
///
/// The checkpoint path gives every tensor its own MTLBuffer: 9,527 of them
/// for OLMoE, costing 7.55 s of uploads at startup. An artifact binds the
/// whole weights section as ONE buffer and addresses tensors by byte
/// offset, so startup is an mmap.
///
/// These are the same kernels as above with their pointer arguments
/// replaced by `(buffer, offset)` pairs carried in a params struct.
pub const Q4_OFFSET_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct OffQ4 {
    ulong w;        // byte offsets into the weights buffer
    ulong s;
    ulong b;
    // A learned additive bias on the projection, which Qwen2 carries
    // on q/k/v. A DIFFERENT tensor from `b` above: that one is the
    // quantisation bias every matrix has. Zero when absent.
    ulong bias;
    uint rows;
    uint cols;
    uint group;
    uint has_bias;
};

kernel void q4_mlx_matvec_off(
    device const uchar* weights [[buffer(0)]],
    device const half*  x       [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    constant OffQ4&     p       [[buffer(3)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    const uint row = gid.x;
    if (row >= p.rows) return;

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

    const uint words_per_group = p.group >> 3;
    float acc = 0.0f;
    for (uint q = tid; q < quads; q += tcount) {
        const uint4 packed = wr[q];
        const uint vbase = q << 2;
        for (uint j = 0; j < 4; ++j) {
            const uint v = vbase + j;
            const uint g = v / words_per_group;
            device const half4* x4 = (device const half4*)(x + (v << 3));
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
        out[row] = t;
    }
}
"#;

/// Offset-addressed MoE kernels.
pub const MOE_OFFSET_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct OffMoe {
    ulong gw, gs, gb;
    ulong uw, us, ub;
    ulong dw, ds, db;
    uint d_model, ffn_dim, group_size, n_active;
    uint e_rows;   // rows per expert in gate/up (= ffn_dim)
    uint d_rows;   // rows per expert in down   (= d_model)
    // 1 for GeLU, 0 for SiLU. Gemma uses GeLU where Llama and Qwen use
    // SiLU; the compiler reads which from the checkpoint and the
    // artifact carries it, so the runtime never has to know the family.
    uint gelu;
};

// The reference uses the TANH approximation, not exact erf-GeLU.
// Substituting one for the other shifts every FFN output slightly and
// the error compounds over layers -- which is a model that reads as
// subtly worse rather than broken.
inline float ffn_act(float v, uint gelu)
{
    if (gelu) {
        // 0.7978845608 = sqrt(2/pi)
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

kernel void moe_gate_up_off(
    device const uchar* weights [[buffer(0)]],
    device const half*  x       [[buffer(1)]],
    device const uint*  sel     [[buffer(2)]],
    device half*        acts    [[buffer(3)]],
    constant OffMoe&    p       [[buffer(4)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    const uint row  = gid.x;
    const uint slot = gid.y;
    if (row >= p.ffn_dim || slot >= p.n_active) return;

    const uint expert = sel[slot];
    const uint tid = tid3.x, tcount = tpg.x;
    const uint words_per_row = p.d_model >> 3;
    const uint quads = words_per_row >> 2;
    const uint groups_per_row = p.d_model / p.group_size;
    const uint words_per_group = p.group_size >> 3;

    // Expert e starts at row e*e_rows within the stacked tensor.
    const ulong wrow = (ulong)expert * p.e_rows + row;
    device const uint4* wg = (device const uint4*)(weights + p.gw) + wrow*quads;
    device const uint4* wu = (device const uint4*)(weights + p.uw) + wrow*quads;
    device const half* sg = (device const half*)(weights + p.gs) + wrow*groups_per_row;
    device const half* bg = (device const half*)(weights + p.gb) + wrow*groups_per_row;
    device const half* su = (device const half*)(weights + p.us) + wrow*groups_per_row;
    device const half* bu = (device const half*)(weights + p.ub) + wrow*groups_per_row;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint q = tid; q < quads; q += tcount) {
        const uint4 pg = wg[q];
        const uint4 pu = wu[q];
        const uint vbase = q << 2;
        for (uint j = 0; j < 4; ++j) {
            const uint v = vbase + j;
            const uint g = v / words_per_group;
            device const half* xp = x + (v << 3);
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
        acts[slot * p.ffn_dim + row] = half(ffn_act(tg, p.gelu) * tu);
    }
}

kernel void moe_down_off(
    device const uchar* weights [[buffer(0)]],
    device const half*  acts    [[buffer(1)]],
    device const uint*  sel     [[buffer(2)]],
    device float*       parts   [[buffer(3)]],
    constant OffMoe&    p       [[buffer(4)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = gid.x << 1;
    const uint slot = gid.y;
    if (row0 >= p.d_model || slot >= p.n_active) return;
    const bool have1 = (row0 + 1) < p.d_model;

    const uint expert = sel[slot];
    const uint tid = tid3.x, tcount = tpg.x;
    const uint words_per_row = p.ffn_dim >> 3;
    const uint quads = words_per_row >> 2;
    const uint groups_per_row = p.ffn_dim / p.group_size;
    const uint words_per_group = p.group_size >> 3;

    const ulong wrow = (ulong)expert * p.d_rows + row0;
    device const uint4* wd = (device const uint4*)(weights + p.dw) + wrow*quads;
    device const uint4* wd1 = wd + quads;
    device const half* sd = (device const half*)(weights + p.ds) + wrow*groups_per_row;
    device const half* bd = (device const half*)(weights + p.db) + wrow*groups_per_row;
    device const half* sd1 = sd + groups_per_row;
    device const half* bd1 = bd + groups_per_row;
    device const half* a = acts + slot * p.ffn_dim;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint q = tid; q < quads; q += tcount) {
        const uint4 k0 = wd[q];
        const uint4 k1 = have1 ? wd1[q] : uint4(0);
        const uint vbase = q << 2;
        for (uint j = 0; j < 4; ++j) {
            const uint v = vbase + j;
            const uint g = v / words_per_group;
            device const half* ap = a + (v << 3);
            const uint w0 = (j==0)?k0.x:(j==1)?k0.y:(j==2)?k0.z:k0.w;
            acc0 += q4_dot8_off(w0, ap, float(sd[g]), float(bd[g]));
            if (have1) {
                const uint w1 = (j==0)?k1.x:(j==1)?k1.y:(j==2)?k1.z:k1.w;
                acc1 += q4_dot8_off(w1, ap, float(sd1[g]), float(bd1[g]));
            }
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    threadgroup float s0[32], s1[32];
    if (lane == 0) { s0[sgid] = acc0; s1[sgid] = acc1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const uint nsg = (tcount + 31) / 32;
        float t0 = 0.0f, t1 = 0.0f;
        for (uint i = 0; i < nsg; ++i) { t0 += s0[i]; t1 += s1[i]; }
        parts[slot * p.d_model + row0] = t0;
        if (have1) parts[slot * p.d_model + row0 + 1] = t1;
    }
}
"#;
