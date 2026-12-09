//! OLMoE inference: load a real checkpoint and generate text.
//!
//! Follows mlx_lm/models/olmoe.py exactly, because any divergence produces
//! fluent-looking nonsense rather than an error:
//!
//!   x = x + o_proj(attn(rope(q_norm(q_proj(norm1(x)))), ...))
//!   x = x + sum_k w_k * down_k(silu(gate_k(norm2(x))) * up_k(norm2(x)))
//!
//! Note q_norm/k_norm apply to the FULL projection (n_heads * head_dim)
//! before the reshape into heads, and RoPE is applied per-head after.

pub const MODEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Must match `OffQ4` in run.rs field for field. The host sends ONE
// struct to every offset-addressed kernel, so a field added there and
// not here shifts `rows`, `cols` and `group` by eight bytes -- the
// embedding then reads garbage dimensions and writes zeros, with no
// error anywhere.
struct OffQ4Embed {
    ulong w, s, b;
    ulong bias;
    uint rows, cols, group, has_bias;
};

// Dequantise one row of an MLX-quantised embedding table into f16.
// Used for the token embedding lookup, which is a gather, not a matmul.
kernel void embed_lookup(device const uint* w      [[buffer(0)]],
                         device const half* scales [[buffer(1)]],
                         device const half* biases [[buffer(2)]],
                         device half* out          [[buffer(3)]],
                         constant uint& token      [[buffer(4)]],
                         constant uint& d          [[buffer(5)]],
                         constant uint& group      [[buffer(6)]],
                         uint3 gid [[thread_position_in_grid]])
{
    const uint i = gid.x;
    if (i >= d) return;
    const uint words_per_row = d >> 3;
    const uint groups_per_row = d / group;
    const uint word = w[token * words_per_row + (i >> 3)];
    const uint nib = (word >> (4 * (i & 7))) & 0xF;
    const uint g = i / group;
    const float s = float(scales[token * groups_per_row + g]);
    const float b = float(biases[token * groups_per_row + g]);
    out[i] = half(float(nib) * s + b);
}

// RoPE applied in place to a [n_heads][head_dim] f16 buffer, at `pos`.
// Non-traditional (NeoX) layout: pairs (i, i + head_dim/2).
kernel void rope_inplace(device half* x        [[buffer(0)]],
                         constant uint& n_heads [[buffer(1)]],
                         constant uint& head_dim[[buffer(2)]],
                         constant uint& pos     [[buffer(3)]],
                         constant float& theta  [[buffer(4)]],
                         uint3 gid [[thread_position_in_grid]])
{
    const uint half_dim = head_dim >> 1;
    const uint total = n_heads * half_dim;
    const uint idx = gid.x;
    if (idx >= total) return;

    const uint h = idx / half_dim;
    const uint i = idx % half_dim;

    const float freq = pow(theta, -float(2 * i) / float(head_dim));
    const float angle = float(pos) * freq;
    const float c = cos(angle), s = sin(angle);

    const uint base = h * head_dim;
    const float a = float(x[base + i]);
    const float b = float(x[base + i + half_dim]);
    x[base + i]            = half(a * c - b * s);
    x[base + i + half_dim] = half(a * s + b * c);
}

// Write this position's K and V into the paged cache.
kernel void kv_write(device const half* k     [[buffer(0)]],
                     device const half* v     [[buffer(1)]],
                     device half* k_pages     [[buffer(2)]],
                     device half* v_pages     [[buffer(3)]],
                     constant uint& pos       [[buffer(4)]],
                     constant uint& page_size [[buffer(5)]],
                     constant uint& n_kv_heads[[buffer(6)]],
                     constant uint& head_dim  [[buffer(7)]],
                     uint3 gid [[thread_position_in_grid]])
{
    const uint n = n_kv_heads * head_dim;
    const uint i = gid.x;
    if (i >= n) return;
    // Identity block table: logical page == physical page.
    const uint page = pos / page_size;
    const uint slot = pos % page_size;
    const uint dst = (page * page_size + slot) * n + i;
    k_pages[dst] = k[i];
    v_pages[dst] = v[i];
}

// argmax over logits. One threadgroup.
kernel void argmax(device const float* logits [[buffer(0)]],
                   device uint* out           [[buffer(1)]],
                   constant uint& n           [[buffer(2)]],
                   uint3 tid3 [[thread_position_in_threadgroup]],
                   uint3 tpg  [[threads_per_threadgroup]])
{
    const uint tid = tid3.x, tcount = tpg.x;
    float best = -INFINITY;
    uint best_i = 0;
    for (uint i = tid; i < n; i += tcount) {
        if (logits[i] > best) { best = logits[i]; best_i = i; }
    }
    threadgroup float sh_v[256];
    threadgroup uint  sh_i[256];
    sh_v[tid] = best; sh_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv = sh_v[0]; uint bi = sh_i[0];
        for (uint i = 1; i < tcount; ++i) {
            if (sh_v[i] > bv) { bv = sh_v[i]; bi = sh_i[i]; }
        }
        out[0] = bi;
    }
}

// Offset-addressed embedding: the table lives inside the weights buffer.
kernel void embed_lookup_off(device const uchar* weights [[buffer(0)]],
                             device half* out            [[buffer(1)]],
                             constant OffQ4Embed& p      [[buffer(2)]],
                             constant uint& token        [[buffer(3)]],
                             uint3 gid [[thread_position_in_grid]])
{
    const uint i = gid.x;
    if (i >= p.cols) return;
    const uint words_per_row = p.cols >> 3;
    const uint groups_per_row = p.cols / p.group;
    device const uint* w = (device const uint*)(weights + p.w);
    device const half* sc = (device const half*)(weights + p.s);
    device const half* bi = (device const half*)(weights + p.b);
    const uint word = w[(ulong)token * words_per_row + (i >> 3)];
    const uint nib = (word >> (4 * (i & 7))) & 0xF;
    const ulong g = (ulong)token * groups_per_row + i / p.group;
    out[i] = half(float(nib) * float(sc[g]) + float(bi[g]));
}

// Embedding lookup for a table left in full precision.
//
// A model with UNTIED embeddings keeps its table in f16: the lookup is
// a row copy, so quantising it costs accuracy on every token and
// saves nothing at the head. Reading such a table through
// `embed_lookup_off` unpacks f16 bytes as 4-bit nibbles and produces
// a plausible-looking vector of the right shape and entirely wrong
// values -- which is a divergence from CUDA at the first token, with
// no crash anywhere.
kernel void embed_lookup_f16(device const uchar* weights [[buffer(0)]],
                             device half* out            [[buffer(1)]],
                             constant OffQ4Embed& p      [[buffer(2)]],
                             constant uint& token        [[buffer(3)]],
                             uint3 gid [[thread_position_in_grid]])
{
    const uint i = gid.x;
    if (i >= p.cols) return;
    device const half* w = (device const half*)(weights + p.w);
    out[i] = w[(ulong)token * p.cols + i];
}

// Copy f32 -> f16 with optional slice offset on the source.
kernel void copy_f32_f16_off(device const float* src [[buffer(0)]],
                             device half* dst        [[buffer(1)]],
                             constant uint& n        [[buffer(2)]],
                             constant uint& src_off  [[buffer(3)]],
                             uint3 gid [[thread_position_in_grid]])
{
    const uint i = gid.x;
    if (i >= n) return;
    dst[i] = half(src[src_off + i]);
}
"#;

/// Config read from the checkpoint's config.json.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub n_experts: usize,
    pub n_active: usize,
    pub vocab_size: usize,
    pub group_size: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
}

impl ModelConfig {
    /// Parse the handful of fields we need from config.json.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let num = |key: &str| -> Option<f64> {
            let pat = format!("\"{key}\"");
            let i = json.find(&pat)?;
            let rest = &json[i + pat.len()..];
            let c = rest.find(':')? + 1;
            let tail = rest[c..].trim_start();
            let end = tail
                .find(|ch: char| {
                    !(ch.is_ascii_digit() || ch == '.' || ch == '-' || ch == 'e' || ch == '+')
                })
                .unwrap_or(tail.len());
            tail[..end].parse::<f64>().ok()
        };
        let need = |k: &str| num(k).ok_or_else(|| format!("config.json missing '{k}'"));

        let d_model = need("hidden_size")? as usize;
        let n_heads = need("num_attention_heads")? as usize;
        Ok(ModelConfig {
            n_layers: need("num_hidden_layers")? as usize,
            d_model,
            n_heads,
            n_kv_heads: need("num_key_value_heads")? as usize,
            head_dim: num("head_dim")
                .map(|v| v as usize)
                .unwrap_or(d_model / n_heads),
            ffn_dim: need("intermediate_size")? as usize,
            n_experts: need("num_experts")? as usize,
            n_active: need("num_experts_per_tok")? as usize,
            vocab_size: need("vocab_size")? as usize,
            group_size: num("group_size").map(|v| v as usize).unwrap_or(64),
            rms_eps: num("rms_norm_eps").unwrap_or(1e-5) as f32,
            rope_theta: num("rope_theta").unwrap_or(10000.0) as f32,
        })
    }
}
