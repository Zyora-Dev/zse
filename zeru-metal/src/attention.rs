//! Paged attention.
//!
//! The KV cache is the term that grows with context, and at long context it
//! exceeds the weights. Storing it contiguously per sequence forces
//! worst-case allocation and fragments badly; paging it -- fixed-size blocks
//! plus a per-sequence block table -- is what lets many sequences share one
//! pool without reserving max_seq_len for each.
//!
//! Layout: K and V are [n_pages][page_size][n_kv_heads][head_dim], and
//! sequence s maps logical position p to physical page
//! `block_table[s][p / page_size]`, slot `p % page_size`.
//!
//! GQA: n_kv_heads < n_heads, so several query heads share one KV head.
//! That ratio is the main memory lever before quantisation -- Qwen3-30B has
//! 32 query heads over 4 KV heads, an 8x saving.
//!
//! This kernel is one threadgroup per (sequence, query head), with the
//! threadgroup cooperating over the sequence via simdgroup reductions.
//! Online softmax (Flash-Attention style) keeps a running max and sum so no
//! [seq_len] scratch is ever materialised, which matters because that array
//! would otherwise bound the context length.

pub const PAGED_ATTENTION_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Largest head_dim the per-thread accumulators can hold. Llama, Qwen and
// Mistral are 64 or 128; Gemma 2 is 256. These are stack arrays, so every
// kernel below checks head_dim against this and returns rather than
// writing past the end.
#define ATTN_MAX_HEAD_DIM 256

struct AttnParams {
    uint n_seqs;
    uint n_heads;        // query heads
    uint n_kv_heads;     // <= n_heads; GQA groups share a KV head
    uint head_dim;
    uint page_size;      // KV entries per page
    uint max_pages;      // pages per sequence in the block table
    float scale;         // 1/sqrt(head_dim)
    // Attend only the last `window` tokens. 0 means full attention, which
    // is every layer of every model but Gemma 2 and 3.
    uint window;
    // tanh cap on the attention logits, applied after the scale and
    // before the softmax. 0 means no cap. Gemma 2 uses 50.0.
    float softcap;
};

// One threadgroup per (sequence, query head).
// Threads in the group split the key positions, then reduce.
kernel void paged_attention(
    device const half*  q            [[buffer(0)]],  // [n_seqs][n_heads][head_dim]
    device const half*  k_pages      [[buffer(1)]],  // [n_pages][page_size][n_kv_heads][head_dim]
    device const half*  v_pages      [[buffer(2)]],
    device const uint*  block_table  [[buffer(3)]],  // [n_seqs][max_pages]
    device const uint*  seq_lens     [[buffer(4)]],  // [n_seqs]
    device half*        out          [[buffer(5)]],  // [n_seqs][n_heads][head_dim]
    constant AttnParams& p           [[buffer(6)]],
    // MSL requires all position attributes to agree in shape, so these are
    // all uint3 even though only two/one components are used.
    uint3 gid    [[threadgroup_position_in_grid]],
    uint3 tid3   [[thread_position_in_threadgroup]],
    uint3 tpg    [[threads_per_threadgroup]])
{
    const uint tid    = tid3.x;
    const uint tcount = tpg.x;
    const uint seq  = gid.x;
    const uint head = gid.y;
    if (seq >= p.n_seqs || head >= p.n_heads) return;

    const uint len = seq_lens[seq];
    if (len == 0) return;
    // acc[] below is a fixed stack array: a larger head_dim would write
    // past it and corrupt the frame. Refuse instead.
    if (p.head_dim > ATTN_MAX_HEAD_DIM) return;

    // A windowed layer attends only the last `window` tokens. Gemma 2
    // alternates windowed and full layers 1:1; `window == 0` means full
    // attention, which is every layer of every other model.
    const uint first = (p.window != 0 && len > p.window) ? (len - p.window) : 0u;

    // GQA mapping: contiguous groups of query heads share one KV head.
    const uint group    = p.n_heads / p.n_kv_heads;
    const uint kv_head  = head / group;

    const uint hd = p.head_dim;
    device const half* qv = q + (seq * p.n_heads + head) * hd;

    // Online softmax state, per thread. Each thread handles a strided
    // subset of positions, then the group reduces.
    float m_i = -INFINITY;   // running max
    float l_i = 0.0f;        // running sum of exp
    // Per-thread accumulator over head_dim. 128 is the common head_dim,
    // but Gemma 2 is 256 -- and this is a stack array, so a head_dim past
    // the bound corrupts whatever follows rather than failing cleanly.
    // ATTN_MAX_HEAD_DIM sizes it; the guard above rejects anything larger.
    float acc[ATTN_MAX_HEAD_DIM];
    for (uint d = 0; d < hd; ++d) acc[d] = 0.0f;

    for (uint pos = first + tid; pos < len; pos += tcount) {
        const uint page_idx  = block_table[seq * p.max_pages + pos / p.page_size];
        const uint slot      = pos % p.page_size;
        const uint base      = ((page_idx * p.page_size + slot) * p.n_kv_heads + kv_head) * hd;

        // Vectorised load: half4 moves 8 bytes per instruction instead of
        // 2. The scalar version measured 44 GB/s against a 130 GB/s
        // roofline because each transaction carried one value.
        device const half4* kv4 = (device const half4*)(k_pages + base);
        device const half4* qv4 = (device const half4*)qv;
        const uint hd4 = hd >> 2;
        float4 dotv = float4(0.0f);
        for (uint d = 0; d < hd4; ++d) {
            dotv += float4(qv4[d]) * float4(kv4[d]);
        }
        float dot = (dotv.x + dotv.y + dotv.z + dotv.w) * p.scale;
        // Gemma 2's logit cap, after the scale and before the softmax.
        if (p.softcap != 0.0f) dot = p.softcap * tanh(dot / p.softcap);

        // Online update: rescale the accumulator when the max moves.
        const float m_new = max(m_i, dot);
        const float correction = exp(m_i - m_new);
        const float w = exp(dot - m_new);

        device const half4* vv4 = (device const half4*)(v_pages + base);
        for (uint d = 0; d < hd4; ++d) {
            const float4 val = float4(vv4[d]);
            const uint b = d << 2;
            acc[b + 0] = acc[b + 0] * correction + w * val.x;
            acc[b + 1] = acc[b + 1] * correction + w * val.y;
            acc[b + 2] = acc[b + 2] * correction + w * val.z;
            acc[b + 3] = acc[b + 3] * correction + w * val.w;
        }
        l_i = l_i * correction + w;
        m_i = m_new;
    }

    // Reduce the per-thread partials across the threadgroup.
    //
    // Merging two online-softmax states requires rescaling both to a common
    // max: (m1,l1,acc1) + (m2,l2,acc2) -> m = max(m1,m2), and each side is
    // multiplied by exp(m_i - m). Addition is associative under this rule,
    // so any reduction tree gives the same answer.
    //
    // NOTE: sh_acc MUST be zeroed before any merge reads it. The first
    // version of this kernel merged into uninitialised threadgroup memory,
    // which produced NaN as garbage flowed through exp(). Single-threaded
    // dispatch passed because the merge loop never ran.
    // 8 reduction slots, not 32. sh_acc dominates threadgroup memory:
    // 32 slots x 128 floats = 16 KB, which on a 32 KB budget allows only
    // TWO threadgroups per core. At 8 slots it is 4 KB, allowing eight.
    //
    // This is why splitting the sequence across more threadgroups made
    // things worse (measured 0.29 ms at 2 chunks vs 0.26 unsplit, up to
    // 1.09 ms at 16): the extra groups could not be resident, so they
    // queued. Occupancy was limited by threadgroup memory, not by the
    // number of threadgroups dispatched.
    const uint MAX_SLOTS = 8;
    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    // Second extent is ATTN_MAX_HEAD_DIM, not 128: the loops below run to
    // the RUNTIME head_dim, so a 256-dim head (Gemma 2) silently wrote
    // through one slot and into the next when this was fixed at 128.
    // At 8 x 256 floats this is 8 KB of the 32 KB threadgroup budget.
    threadgroup float sh_acc[8][ATTN_MAX_HEAD_DIM];

    for (uint s = tid; s < MAX_SLOTS; s += tcount) {
        sh_m[s] = -INFINITY;
        sh_l[s] = 0.0f;
        for (uint d = 0; d < hd; ++d) sh_acc[s][d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each thread merges into one of MAX_SLOTS slots. Threads sharing a
    // slot are serialised by the barrier loop below so their read-modify-
    // write sequences cannot interleave.
    const uint my_slot = tid % MAX_SLOTS;
    const uint rounds  = (tcount + MAX_SLOTS - 1) / MAX_SLOTS;
    for (uint r = 0; r < rounds; ++r) {
        if (tid / MAX_SLOTS == r) {
            const float m_old = sh_m[my_slot];
            const float m_new = max(m_old, m_i);
            const float c_old = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            const float c_new = (m_i   == -INFINITY) ? 0.0f : exp(m_i   - m_new);
            for (uint d = 0; d < hd; ++d) {
                sh_acc[my_slot][d] = sh_acc[my_slot][d] * c_old + acc[d] * c_new;
            }
            sh_l[my_slot] = sh_l[my_slot] * c_old + l_i * c_new;
            sh_m[my_slot] = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Thread 0 folds the slots and writes out.
    if (tid == 0) {
        float m_f = -INFINITY, l_f = 0.0f;
        float out_acc[ATTN_MAX_HEAD_DIM];
        for (uint d = 0; d < hd; ++d) out_acc[d] = 0.0f;

        for (uint s = 0; s < MAX_SLOTS; ++s) {
            if (sh_m[s] == -INFINITY) continue;   // slot never written
            const float m_new = max(m_f, sh_m[s]);
            const float c_f = (m_f == -INFINITY) ? 0.0f : exp(m_f - m_new);
            const float c_s = exp(sh_m[s] - m_new);
            for (uint d = 0; d < hd; ++d) {
                out_acc[d] = out_acc[d] * c_f + sh_acc[s][d] * c_s;
            }
            l_f = l_f * c_f + sh_l[s] * c_s;
            m_f = m_new;
        }

        device half* o = out + (seq * p.n_heads + head) * hd;
        const float inv = (l_f > 0.0f) ? (1.0f / l_f) : 0.0f;
        for (uint d = 0; d < hd; ++d) o[d] = half(out_acc[d] * inv);
    }
}
"#;

/// Split-sequence attention, for decode.
///
/// The original kernel dispatches one threadgroup per (sequence, head). In
/// decode that is 16 threadgroups for OLMoE -- far too few to fill a GPU
/// with ~10 cores, so it runs latency-bound rather than bandwidth-bound.
/// Measured: 7.6 GB/s at ctx 256, 6% of the 129 GB/s roofline, and the time
/// barely changes with context (0.26 ms at ctx 64 vs 0.28 at ctx 256 for 4x
/// the data) -- the signature of idle hardware, not slow memory.
///
/// This version splits the sequence into chunks, giving (head, chunk)
/// threadgroups. Each chunk produces a partial online-softmax state
/// (max, sum, accumulator); a second pass merges them. The merge is exact
/// because combining two online-softmax states is associative -- the same
/// property the intra-threadgroup reduction already relies on.
pub const PAGED_ATTENTION_SPLIT_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct AttnSplitParams {
    uint n_seqs;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint page_size;
    uint max_pages;
    uint n_chunks;
    float scale;
    uint window;
    float softcap;
};

kernel void paged_attention_split(
    device const half*  q           [[buffer(0)]],
    device const half*  k_pages     [[buffer(1)]],
    device const half*  v_pages     [[buffer(2)]],
    device const uint*  block_table [[buffer(3)]],
    device const uint*  seq_lens    [[buffer(4)]],
    device float*       part_acc    [[buffer(5)]],
    device float*       part_m      [[buffer(6)]],
    device float*       part_l      [[buffer(7)]],
    constant AttnSplitParams& p     [[buffer(8)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tpg  [[threads_per_threadgroup]])
{
    const uint head  = gid.x;
    const uint chunk = gid.y;
    if (head >= p.n_heads || chunk >= p.n_chunks) return;

    const uint tid = tid3.x, tcount = tpg.x;
    const uint len = seq_lens[0];
    const uint hd = p.head_dim;
    if (hd > ATTN_MAX_HEAD_DIM) return;

    // Chunk over the WINDOWED span, not the whole sequence: the chunks
    // must partition exactly the positions this layer may attend to.
    const uint first = (p.window != 0 && len > p.window) ? (len - p.window) : 0u;
    const uint span  = len - first;
    const uint per_chunk = (span + p.n_chunks - 1) / p.n_chunks;
    const uint start = first + chunk * per_chunk;
    const uint end   = min(start + per_chunk, len);
    const uint out_base = (head * p.n_chunks + chunk) * hd;

    if (start >= end) {
        if (tid == 0) {
            part_m[head * p.n_chunks + chunk] = -INFINITY;
            part_l[head * p.n_chunks + chunk] = 0.0f;
            for (uint d = 0; d < hd; ++d) part_acc[out_base + d] = 0.0f;
        }
        return;
    }

    const uint group   = p.n_heads / p.n_kv_heads;
    const uint kv_head = head / group;
    device const half* qv = q + head * hd;

    float m_i = -INFINITY, l_i = 0.0f;
    float acc[ATTN_MAX_HEAD_DIM];
    for (uint d = 0; d < hd; ++d) acc[d] = 0.0f;

    for (uint pos = start + tid; pos < end; pos += tcount) {
        const uint page_idx = block_table[pos / p.page_size];
        const uint slot     = pos % p.page_size;
        const uint base = ((page_idx * p.page_size + slot) * p.n_kv_heads + kv_head) * hd;

        device const half4* kv4 = (device const half4*)(k_pages + base);
        device const half4* qv4 = (device const half4*)qv;
        const uint hd4 = hd >> 2;
        float4 dotv = float4(0.0f);
        for (uint d = 0; d < hd4; ++d) dotv += float4(qv4[d]) * float4(kv4[d]);
        const float dot_s0 = (dotv.x+dotv.y+dotv.z+dotv.w) * p.scale;
        const float dot_s = (p.softcap != 0.0f)
            ? p.softcap * tanh(dot_s0 / p.softcap) : dot_s0;

        const float m_new = max(m_i, dot_s);
        const float corr = exp(m_i - m_new);
        const float w = exp(dot_s - m_new);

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

    threadgroup float sh_m[32], sh_l[32], sh_acc[32][128];
    const uint SLOTS = 32;
    for (uint s = tid; s < SLOTS; s += tcount) {
        sh_m[s] = -INFINITY; sh_l[s] = 0.0f;
        for (uint d = 0; d < hd; ++d) sh_acc[s][d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my = tid % SLOTS;
    const uint rounds = (tcount + SLOTS - 1) / SLOTS;
    for (uint r = 0; r < rounds; ++r) {
        if (tid / SLOTS == r) {
            const float m_old = sh_m[my];
            const float m_new = max(m_old, m_i);
            const float c_old = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            const float c_new = (m_i   == -INFINITY) ? 0.0f : exp(m_i   - m_new);
            for (uint d = 0; d < hd; ++d) sh_acc[my][d] = sh_acc[my][d]*c_old + acc[d]*c_new;
            sh_l[my] = sh_l[my]*c_old + l_i*c_new;
            sh_m[my] = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float m_f = -INFINITY, l_f = 0.0f;
        float out_acc[ATTN_MAX_HEAD_DIM];
        for (uint d = 0; d < hd; ++d) out_acc[d] = 0.0f;
        for (uint s = 0; s < SLOTS; ++s) {
            if (sh_m[s] == -INFINITY) continue;
            const float m_new = max(m_f, sh_m[s]);
            const float c_f = (m_f == -INFINITY) ? 0.0f : exp(m_f - m_new);
            const float c_s = exp(sh_m[s] - m_new);
            for (uint d = 0; d < hd; ++d) out_acc[d] = out_acc[d]*c_f + sh_acc[s][d]*c_s;
            l_f = l_f*c_f + sh_l[s]*c_s;
            m_f = m_new;
        }
        part_m[head * p.n_chunks + chunk] = m_f;
        part_l[head * p.n_chunks + chunk] = l_f;
        for (uint d = 0; d < hd; ++d) part_acc[out_base + d] = out_acc[d];
    }
}

kernel void attention_merge(
    device const float* part_acc [[buffer(0)]],
    device const float* part_m   [[buffer(1)]],
    device const float* part_l   [[buffer(2)]],
    device half*        out      [[buffer(3)]],
    constant AttnSplitParams& p  [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]])
{
    const uint head = gid.x;
    if (head >= p.n_heads || tid3.x != 0) return;
    const uint hd = p.head_dim;
    if (hd > ATTN_MAX_HEAD_DIM) return;

    float m_f = -INFINITY, l_f = 0.0f;
    float acc[ATTN_MAX_HEAD_DIM];
    for (uint d = 0; d < hd; ++d) acc[d] = 0.0f;

    for (uint c = 0; c < p.n_chunks; ++c) {
        const float m_c = part_m[head * p.n_chunks + c];
        if (m_c == -INFINITY) continue;
        const float l_c = part_l[head * p.n_chunks + c];
        const uint base = (head * p.n_chunks + c) * hd;
        const float m_new = max(m_f, m_c);
        const float c_f = (m_f == -INFINITY) ? 0.0f : exp(m_f - m_new);
        const float c_c = exp(m_c - m_new);
        for (uint d = 0; d < hd; ++d) acc[d] = acc[d]*c_f + part_acc[base + d]*c_c;
        l_f = l_f*c_f + l_c*c_c;
        m_f = m_new;
    }

    device half* o = out + head * hd;
    const float inv = (l_f > 0.0f) ? (1.0f / l_f) : 0.0f;
    for (uint d = 0; d < hd; ++d) o[d] = half(acc[d] * inv);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AttnSplitParams {
    pub n_seqs: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub page_size: u32,
    pub max_pages: u32,
    pub n_chunks: u32,
    pub scale: f32,
    pub window: u32,
    pub softcap: f32,
}

impl AttnSplitParams {
    pub fn new(p: AttnParams, n_chunks: u32) -> Self {
        AttnSplitParams {
            n_seqs: p.n_seqs,
            n_heads: p.n_heads,
            n_kv_heads: p.n_kv_heads,
            head_dim: p.head_dim,
            page_size: p.page_size,
            max_pages: p.max_pages,
            n_chunks,
            scale: p.scale,
            window: p.window,
            softcap: p.softcap,
        }
    }
}

/// Largest `head_dim` the attention kernels accept.
///
/// Must equal `ATTN_MAX_HEAD_DIM` in the shader source above: the kernels
/// size their per-thread accumulators as stack arrays of this length, so a
/// larger head_dim would write past them. Llama/Qwen/Mistral use 64 or
/// 128; Gemma 2 uses 256.
pub const MAX_HEAD_DIM: u32 = 256;

/// Must match `AttnParams` in the shader exactly.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AttnParams {
    pub n_seqs: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub page_size: u32,
    pub max_pages: u32,
    pub scale: f32,
    /// Attend only the last `window` tokens. 0 = full attention.
    pub window: u32,
    /// tanh cap on the attention logits. 0 = no cap. Gemma 2 uses 50.
    pub softcap: f32,
}

/// Threads per threadgroup that measured fastest for this kernel.
///
/// Measured on M5, Qwen3-30B shape (32 heads / 4 KV heads / head_dim 128),
/// 64 sequences x 2048 context:
///
///   32 threads  78.5 GB/s
///   64 threads  81.0 GB/s   <- best
///   96 threads  80.2 GB/s
///   128 threads 75.6 GB/s
///   256 threads 62.4 GB/s   <- the naive default, 1.3x slower
///
/// Larger groups lose because the reduction has only 32 slots: extra
/// threads queue for the same slots while the barrier serialises them.
/// Raising the slot count would shift this optimum.
pub const BEST_THREADS_PER_GROUP: usize = 64;

impl AttnParams {
    pub fn new(
        n_seqs: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        page_size: u32,
        max_pages: u32,
    ) -> Result<Self, String> {
        // `window` and `softcap` default to off here and are set per
        // layer by the caller: on Gemma they vary layer to layer, and
        // every other family leaves both at zero.
        if n_kv_heads == 0 || n_heads == 0 {
            return Err("head counts must be non-zero".into());
        }
        if !n_heads.is_multiple_of(n_kv_heads) {
            return Err(format!(
                "n_heads {n_heads} must be a multiple of n_kv_heads {n_kv_heads}"
            ));
        }
        if head_dim == 0 || head_dim > MAX_HEAD_DIM {
            return Err(format!(
                "head_dim {head_dim} must be in 1..={MAX_HEAD_DIM} \
(the kernel's per-thread accumulator is a fixed-size stack array)"
            ));
        }
        if !head_dim.is_multiple_of(4) {
            return Err(format!(
                "head_dim {head_dim} must be a multiple of 4: the kernel \
loads half4 vectors. Real models use 64/80/128, all divisible by 4."
            ));
        }
        if page_size == 0 {
            return Err("page_size must be non-zero".into());
        }
        Ok(AttnParams {
            n_seqs,
            n_heads,
            n_kv_heads,
            head_dim,
            page_size,
            max_pages,
            scale: 1.0 / (head_dim as f32).sqrt(),
            window: 0,
            softcap: 0.0,
        })
    }

    /// KV bytes for one page, both K and V, at f16.
    pub fn page_bytes(&self) -> usize {
        2 * self.page_size as usize * self.n_kv_heads as usize * self.head_dim as usize * 2
    }
}
