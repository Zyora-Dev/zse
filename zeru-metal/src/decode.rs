//! One MoE decode step, end to end.
//!
//! Wires the pieces together so tokens/sec can be measured rather than
//! estimated from component bandwidths.
//!
//! WHAT IS REAL: paged attention, Q4 expert matmuls, RMSNorm, SwiGLU,
//! the router (argmax over gate logits), and the residual stream. These
//! run as actual Metal kernels on actual weights.
//!
//! WHAT IS NOT: weights are random rather than a trained checkpoint, so
//! outputs are meaningless numbers. Embedding and the LM head are skipped.
//! RoPE is absorbed into the (random) Q/K projections. This measures the
//! COST of a decode step, not its correctness as language modelling.
//!
//! That distinction matters: the tokens/sec here is an upper bound on what
//! a real model achieves, because a real one adds the LM head over the
//! vocabulary and the embedding lookup.

pub const DECODE_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// RMSNorm: x * rsqrt(mean(x^2) + eps) * weight.
// One threadgroup, d_model <= 8192.
kernel void rmsnorm(device const half* x      [[buffer(0)]],
                    device const half* weight [[buffer(1)]],
                    device half* out          [[buffer(2)]],
                    constant uint& d          [[buffer(3)]],
                    constant float& eps       [[buffer(4)]],
                    uint3 tid3 [[thread_position_in_threadgroup]],
                    uint3 tpg  [[threads_per_threadgroup]],
                    uint lane  [[thread_index_in_simdgroup]],
                    uint sgid  [[simdgroup_index_in_threadgroup]])
{
    const uint tid = tid3.x, n = tpg.x;
    float sum = 0.0f;
    for (uint i = tid; i < d; i += n) {
        const float v = float(x[i]);
        sum += v * v;
    }
    sum = simd_sum(sum);

    threadgroup float partial[32];
    if (lane == 0) partial[sgid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float scale_sh;
    if (tid == 0) {
        float total = 0.0f;
        const uint nsg = (n + 31) / 32;
        for (uint i = 0; i < nsg; ++i) total += partial[i];
        scale_sh = rsqrt(total / float(d) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float s = scale_sh;
    for (uint i = tid; i < d; i += n) {
        out[i] = half(float(x[i]) * s * float(weight[i]));
    }
}

// Offset-addressed RMSNorm: the weight lives inside the weights buffer.
kernel void rmsnorm_off(device const half* x       [[buffer(0)]],
                        device const uchar* weights[[buffer(1)]],
                        device half* out           [[buffer(2)]],
                        constant ulong& w_off      [[buffer(3)]],
                        constant uint& d           [[buffer(4)]],
                        constant float& eps        [[buffer(5)]],
                        uint3 tid3 [[thread_position_in_threadgroup]],
                        uint3 tpg  [[threads_per_threadgroup]],
                        uint lane  [[thread_index_in_simdgroup]],
                        uint sgid  [[simdgroup_index_in_threadgroup]])
{
    device const half* weight = (device const half*)(weights + w_off);
    const uint tid = tid3.x, n = tpg.x;
    float sum = 0.0f;
    for (uint i = tid; i < d; i += n) {
        const float v = float(x[i]);
        sum += v * v;
    }
    sum = simd_sum(sum);
    threadgroup float partial[32];
    threadgroup float scale_sh;
    if (lane == 0) partial[sgid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        const uint nsg = (n + 31) / 32;
        for (uint i = 0; i < nsg; ++i) total += partial[i];
        scale_sh = rsqrt(total / float(d) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s = scale_sh;
    for (uint i = tid; i < d; i += n) {
        out[i] = half(float(x[i]) * s * float(weight[i]));
    }
}

// RMSNorm with the weight read as (1 + w).
//
// Gemma stores its norm weights centred on zero and the reference adds
// one at use; Llama and Qwen store them centred on one. Reading the
// wrong convention scales every activation by roughly the wrong factor,
// so the artifact carries NORM_OFFSET_ONE and the host picks the kernel.
kernel void rmsnorm_off1(device const half* x       [[buffer(0)]],
                         device const uchar* weights[[buffer(1)]],
                         device half* out           [[buffer(2)]],
                         constant ulong& w_off      [[buffer(3)]],
                         constant uint& d           [[buffer(4)]],
                         constant float& eps        [[buffer(5)]],
                         uint3 tid3 [[thread_position_in_threadgroup]],
                         uint3 tpg  [[threads_per_threadgroup]],
                         uint lane  [[thread_index_in_simdgroup]],
                         uint sgid  [[simdgroup_index_in_threadgroup]])
{
    device const half* weight = (device const half*)(weights + w_off);
    const uint tid = tid3.x, n = tpg.x;
    float sum = 0.0f;
    for (uint i = tid; i < d; i += n) {
        const float v = float(x[i]);
        sum += v * v;
    }
    sum = simd_sum(sum);
    threadgroup float partial[32];
    threadgroup float scale_sh;
    if (lane == 0) partial[sgid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        const uint nsg = (n + 31) / 32;
        for (uint i = 0; i < nsg; ++i) total += partial[i];
        scale_sh = rsqrt(total / float(d) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s = scale_sh;
    for (uint i = tid; i < d; i += n) {
        out[i] = half(float(x[i]) * s * (1.0f + float(weight[i])));
    }
}

// Normalise `src`, then ADD it into the residual: Gemma's sandwich norms.
//
// Llama norms a sub-layer's INPUT on the way in; Gemma 2/3 additionally
// norms its OUTPUT on the way out, and that output is what gets added to
// the residual. Both of Gemma's uses -- after attention and after the
// FFN -- have this shape, so one kernel serves both. `src` is f32
// because the FFN reduce writes f32 partials.
kernel void norm_then_accum(device half* residual    [[buffer(0)]],
                            device const float* src  [[buffer(1)]],
                            device const uchar* weights [[buffer(2)]],
                            constant ulong& w_off    [[buffer(3)]],
                            constant uint& d         [[buffer(4)]],
                            constant float& eps      [[buffer(5)]],
                            constant uint& offset_one[[buffer(6)]],
                            uint3 tid3 [[thread_position_in_threadgroup]],
                            uint3 tpg  [[threads_per_threadgroup]],
                            uint lane  [[thread_index_in_simdgroup]],
                            uint sgid  [[simdgroup_index_in_threadgroup]])
{
    device const half* weight = (device const half*)(weights + w_off);
    const uint tid = tid3.x, n = tpg.x;
    float sum = 0.0f;
    for (uint i = tid; i < d; i += n) {
        const float v = src[i];
        sum += v * v;
    }
    sum = simd_sum(sum);
    threadgroup float partial[32];
    threadgroup float scale_sh;
    if (lane == 0) partial[sgid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        const uint nsg = (n + 31) / 32;
        for (uint i = 0; i < nsg; ++i) total += partial[i];
        scale_sh = rsqrt(total / float(d) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = scale_sh;
    for (uint i = tid; i < d; i += n) {
        const float w = offset_one ? (1.0f + float(weight[i]))
                                   : float(weight[i]);
        residual[i] = half(float(residual[i]) + src[i] * sc * w);
    }
}

// Scale the embedding by sqrt(d_model), in place.
//
// Gemma folds this into the embedding lookup. Kept separate so the
// shared lookup kernel stays identical for every model.
kernel void scale_embed(device half* x        [[buffer(0)]],
                        constant uint& d      [[buffer(1)]],
                        constant float& mul   [[buffer(2)]],
                        uint gid [[thread_position_in_grid]])
{
    if (gid >= d) return;
    x[gid] = half(float(x[gid]) * mul);
}

// Gemma 2's final-logit cap. Monotone, so argmax is unaffected, but
// applied anyway so a sampler added later reads the distribution the
// model was actually trained to produce.
kernel void softcap_logits(device float* logits [[buffer(0)]],
                           constant uint& n     [[buffer(1)]],
                           constant float& cap  [[buffer(2)]],
                           uint gid [[thread_position_in_grid]])
{
    if (cap == 0.0f || gid >= n) return;
    logits[gid] = cap * tanh(logits[gid] / cap);
}

// Router: softmax over ALL experts, then top-k of the probabilities.
//
// Two details verified against mlx_lm/models/olmoe.py:
//
//  1. The weight is softmax(logits)[expert], NOT exp(logit). Softmax
//     normalises over every expert, including those not selected.
//  2. OLMoE sets `norm_topk_prob = false`, so the selected weights are used
//     as-is and sum to ~0.999. Dividing by their sum -- which an earlier
//     version did unconditionally -- doubled every layer's output.
//     Qwen3 sets it true, hence the flag.
//
// Parallelised across a threadgroup. The single-threaded version measured
// 0.066 ms per call -- more than the entire 50,304-row LM head matmul --
// because one thread scanned 64 experts k times while the rest idled.
kernel void router_topk(device const float* logits [[buffer(0)]],
                        device uint* out_experts   [[buffer(1)]],
                        device float* out_weights  [[buffer(2)]],
                        constant uint& n_experts   [[buffer(3)]],
                        constant uint& k           [[buffer(4)]],
                        constant uint& norm_topk   [[buffer(5)]],
                        uint3 tid3 [[thread_position_in_threadgroup]],
                        uint3 tpg  [[threads_per_threadgroup]])
{
    const uint tid = tid3.x, tcount = tpg.x;

    threadgroup float sh_max[64];
    threadgroup float sh_sum[64];
    threadgroup float sh_best[64];
    threadgroup uint  sh_bi[64];
    threadgroup bool  taken[256];
    threadgroup float denom_sh;
    threadgroup float maxl_sh;

    // Stable softmax denominator, computed cooperatively.
    float m = -INFINITY;
    for (uint i = tid; i < n_experts; i += tcount) m = max(m, logits[i]);
    sh_max[min(tid, 63u)] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mm = -INFINITY;
        for (uint i = 0; i < min(tcount, 64u); ++i) mm = max(mm, sh_max[i]);
        maxl_sh = mm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float maxl = maxl_sh;

    float sum = 0.0f;
    for (uint i = tid; i < n_experts; i += tcount) sum += exp(logits[i] - maxl);
    sh_sum[min(tid, 63u)] = sum;
    for (uint i = tid; i < n_experts; i += tcount) taken[i] = false;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float d = 0.0f;
        for (uint i = 0; i < min(tcount, 64u); ++i) d += sh_sum[i];
        denom_sh = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float denom = denom_sh;

    // k selection passes, each a parallel argmax over the untaken set.
    for (uint s = 0; s < k; ++s) {
        float best = -INFINITY;
        uint best_i = 0;
        for (uint i = tid; i < n_experts; i += tcount) {
            if (!taken[i] && logits[i] > best) { best = logits[i]; best_i = i; }
        }
        sh_best[min(tid, 63u)] = best;
        sh_bi[min(tid, 63u)] = best_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float bv = -INFINITY; uint bi = 0;
            for (uint i = 0; i < min(tcount, 64u); ++i) {
                if (sh_best[i] > bv) { bv = sh_best[i]; bi = sh_bi[i]; }
            }
            taken[bi] = true;
            out_experts[s] = bi;
            out_weights[s] = exp(bv - maxl) / denom;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (norm_topk != 0 && tid == 0) {
        float t = 0.0f;
        for (uint s = 0; s < k; ++s) t += out_weights[s];
        for (uint s = 0; s < k; ++s) out_weights[s] /= t;
    }
}

// SwiGLU: silu(gate) * up, elementwise.
kernel void swiglu(device const float* gate [[buffer(0)]],
                   device const float* up   [[buffer(1)]],
                   device half* out         [[buffer(2)]],
                   constant uint& n         [[buffer(3)]],
                   uint3 gid [[thread_position_in_grid]])
{
    const uint i = gid.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = half((g / (1.0f + exp(-g))) * up[i]);
}

// Weighted accumulate into the residual stream: dst += w * src.
kernel void accum_scaled(device half* dst        [[buffer(0)]],
                         device const float* src [[buffer(1)]],
                         constant float& w       [[buffer(2)]],
                         constant uint& n        [[buffer(3)]],
                         uint3 gid [[thread_position_in_grid]])
{
    const uint i = gid.x;
    if (i >= n) return;
    dst[i] = half(float(dst[i]) + w * src[i]);
}

// f32 -> f16 cast, for feeding matmul output back as matmul input.
kernel void cast_f32_f16(device const float* src [[buffer(0)]],
                         device half* dst        [[buffer(1)]],
                         constant uint& n        [[buffer(2)]],
                         uint3 gid [[thread_position_in_grid]])
{
    const uint i = gid.x;
    if (i >= n) return;
    dst[i] = half(src[i]);
}
"#;

/// Shape of one MoE layer, matching Qwen3-30B-A3B.
#[derive(Clone, Copy, Debug)]
pub struct LayerShape {
    pub d_model: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub ffn_dim: u32,
    pub n_experts: u32,
    pub n_active: u32,
    pub group_size: u32,
}

impl LayerShape {
    /// OLMoE-1B-7B: 16 layers, 64 experts, 8 active, MHA (no GQA).
    pub fn olmoe_1b_7b() -> Self {
        LayerShape {
            d_model: 2048,
            n_heads: 16,
            n_kv_heads: 16,
            head_dim: 128,
            ffn_dim: 1024,
            n_experts: 64,
            n_active: 8,
            group_size: 64,
        }
    }

    pub fn qwen3_30b_a3b() -> Self {
        LayerShape {
            d_model: 2048,
            n_heads: 32,
            n_kv_heads: 4,
            head_dim: 128,
            ffn_dim: 768,
            n_experts: 128,
            n_active: 8,
            group_size: 64,
        }
    }

    /// Bytes of expert weight read per token, for THIS layer.
    /// Three matrices (gate, up, down) per active expert, at 4 bits.
    pub fn expert_bytes_per_token(&self) -> u64 {
        let per_expert = self.ffn_dim as u64 * self.d_model as u64 * 3 / 2;
        let scales = self.ffn_dim as u64 * self.d_model as u64 * 3 / self.group_size as u64 * 2;
        (per_expert + scales) * self.n_active as u64
    }

    /// Bytes of attention weight read per token (Q/K/V/O projections).
    pub fn attn_weight_bytes(&self) -> u64 {
        let q = self.d_model as u64 * (self.n_heads * self.head_dim) as u64;
        let kv = 2 * self.d_model as u64 * (self.n_kv_heads * self.head_dim) as u64;
        let o = (self.n_heads * self.head_dim) as u64 * self.d_model as u64;
        (q + kv + o) / 2
    }
}
