// The non-MoE half of a decode step: embedding, norms, RoPE, KV write,
// paged attention, router, and argmax.
//
// Ports of zeru-metal's equivalents. Where the Metal version was tuned for
// a narrow GPU with little threadgroup memory, these are sized for an A100
// (108 SMs, 48 KB shared per block by default).

#include <cuda_fp16.h>
#include <cstdint>

struct AttnParams {
    unsigned int n_heads;
    unsigned int n_kv_heads;
    unsigned int head_dim;
    unsigned int page_size;
    unsigned int max_pages;
    unsigned int seq_len;
    float scale;
};

struct Q4Params { unsigned int n_rows, n_cols, group_size; };

// ---- embedding -------------------------------------------------------

// `token` and `pos` arrive through device memory rather than as kernel
// arguments. A captured CUDA graph bakes argument VALUES in at capture
// time, so a per-token scalar passed by value would be frozen at whatever
// it held during capture. Reading it from a buffer the host updates in
// place keeps the graph correct across tokens.
extern "C" __global__ void embed_lookup(
    const unsigned int* __restrict__ w,
    const __half* __restrict__ scales,
    const __half* __restrict__ biases,
    __half* __restrict__ out,
    const unsigned int* __restrict__ token_ptr,
    unsigned int d, unsigned int group)
{
    const unsigned int token = token_ptr[0];
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    const unsigned int words_per_row = d >> 3;
    const unsigned int groups_per_row = d / group;
    const unsigned int word = w[(size_t)token * words_per_row + (i >> 3)];
    const unsigned int nib = (word >> (4 * (i & 7))) & 0xF;
    const size_t g = (size_t)token * groups_per_row + i / group;
    out[i] = __float2half((float)nib * __half2float(scales[g]) + __half2float(biases[g]));
}

// ---- rmsnorm ---------------------------------------------------------
//
// One block. d <= 8192, so a single block with a shared-memory reduction
// is enough; splitting it would cost more in launches than it saves.

extern "C" __global__ void rmsnorm(
    const __half* __restrict__ x, const __half* __restrict__ weight,
    __half* __restrict__ out, unsigned int d, float eps)
{
    const unsigned int tid = threadIdx.x, n = blockDim.x;
    float sum = 0.0f;
    for (unsigned int i = tid; i < d; i += n) {
        const float v = __half2float(x[i]);
        sum = fmaf(v, v, sum);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);

    __shared__ float partial[32];
    __shared__ float scale_sh;
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        const unsigned int nw = (n + 31) >> 5;
        for (unsigned int i = 0; i < nw; ++i) t += partial[i];
        scale_sh = rsqrtf(t / (float)d + eps);
    }
    __syncthreads();

    const float s = scale_sh;
    for (unsigned int i = tid; i < d; i += n) {
        out[i] = __float2half(__half2float(x[i]) * s * __half2float(weight[i]));
    }
}

// ---- RoPE ------------------------------------------------------------
//
// Non-traditional (NeoX) layout: pairs (i, i + head_dim/2).

// RoPE across a batch: each sequence rotates by its OWN position.
//
// That is the whole difference from the single-sequence kernel and the
// reason positions are a device array rather than a scalar -- in a
// continuous batch the sequences are at different lengths by
// construction, since they were admitted at different times.
// Router top-k across a batch: one block per sequence.
//
// Each thread owns one expert, as in the single-sequence version --
// launching fewer threads than experts silently drops the rest, which
// produced correct output on OLMoE (64 experts) and wrong output on
// Qwen3 (128) until it was caught. The caller must still launch at
// least n_experts threads.
// Append this step's k/v into each sequence's own page.
//
// A sequence's position decides which page and which slot within it,
// and its block table says which physical page that is. Two sequences
// at the same position write different pages, which is exactly what
// the page scheduler guarantees.
extern "C" __global__ void kv_append_batch(
    __half* __restrict__ k_pages,
    __half* __restrict__ v_pages,
    const __half* __restrict__ k_new,
    const __half* __restrict__ v_new,
    const unsigned int* __restrict__ pos,
    const unsigned int* __restrict__ tables,
    unsigned int batch,
    unsigned int table_stride,
    unsigned int page_size,
    unsigned int n_kv_heads,
    unsigned int head_dim)
{
    const unsigned int seq = blockIdx.y;
    if (seq >= batch) return;
    const unsigned int kvdim = n_kv_heads * head_dim;
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kvdim) return;

    const unsigned int p = pos[seq];
    const unsigned int page = tables[(size_t)seq * table_stride + p / page_size];
    const unsigned int slot = p % page_size;
    const unsigned int head = i / head_dim;
    const unsigned int d = i % head_dim;
    const size_t dst =
        (((size_t)page * page_size + slot) * n_kv_heads + head) * head_dim + d;
    const size_t src = (size_t)seq * kvdim + i;

    k_pages[dst] = k_new[src];
    v_pages[dst] = v_new[src];
}

// Widen f16 to f32 in place or into another buffer.
//
// The batched matvec writes __half because that is what the next
// projection reads, but the residual accumulator and the sampler read
// f32. One pass rather than a cast fused into every producer.
extern "C" __global__ void half_to_float(
    const __half* __restrict__ src, float* __restrict__ dst, unsigned int n)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

extern "C" __global__ void router_topk_batch(
    const float* __restrict__ logits,
    unsigned int* __restrict__ out_experts,
    float* __restrict__ out_weights,
    unsigned int n_experts, unsigned int k, unsigned int norm_topk,
    unsigned int batch)
{
    const unsigned int seq = blockIdx.x;
    if (seq >= batch) return;
    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    if (tcount < n_experts) {
        // Poison rather than truncate: a silently short launch is far
        // harder to find than an obviously wrong expert id.
        if (tid == 0) {
            for (unsigned int i = 0; i < k; ++i)
                out_experts[(size_t)seq * k + i] = 0xffffffffu;
        }
        return;
    }

    const float* ls = logits + (size_t)seq * n_experts;

    // Softmax over all experts, then pick the top k by scanning once
    // per slot: k is 8 and n_experts 64-128, so this beats a sort and
    // needs no shared staging.
    __shared__ unsigned int chosen_i[32];
    if (tid == 0) {
        float mx = -INFINITY;
        for (unsigned int i = 0; i < n_experts; ++i) mx = fmaxf(mx, ls[i]);
        float sum = 0.0f;
        for (unsigned int i = 0; i < n_experts; ++i) sum += __expf(ls[i] - mx);

        float taken[32];
        for (unsigned int s = 0; s < k; ++s) {
            float best = -INFINITY;
            unsigned int arg = 0;
            for (unsigned int i = 0; i < n_experts; ++i) {
                bool used = false;
                for (unsigned int j = 0; j < s; ++j)
                    if (chosen_i[j] == i) { used = true; break; }
                if (!used && ls[i] > best) { best = ls[i]; arg = i; }
            }
            chosen_i[s] = arg;
            taken[s] = __expf(best - mx) / sum;
        }
        float wsum = 0.0f;
        for (unsigned int s = 0; s < k; ++s) wsum += taken[s];
        for (unsigned int s = 0; s < k; ++s) {
            out_experts[(size_t)seq * k + s] = chosen_i[s];
            out_weights[(size_t)seq * k + s] =
                norm_topk ? taken[s] / wsum : taken[s];
        }
    }
}

extern "C" __global__ void rope_batch(
    __half* __restrict__ x, unsigned int n_heads, unsigned int head_dim,
    const unsigned int* __restrict__ pos, float theta,
    unsigned int batch, unsigned int stride)
{
    const unsigned int seq = blockIdx.y;
    if (seq >= batch) return;
    const unsigned int half_dim = head_dim >> 1;
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_heads * half_dim) return;

    const unsigned int h = idx / half_dim, i = idx % half_dim;
    const float freq = __powf(theta, -(float)(2*i) / (float)head_dim);
    const float angle = (float)pos[seq] * freq;
    float c, sn;
    __sincosf(angle, &sn, &c);

    __half* xs = x + (size_t)seq * stride;
    const unsigned int base = h * head_dim;
    const float a = __half2float(xs[base + i]);
    const float b = __half2float(xs[base + i + half_dim]);
    xs[base + i]            = __float2half(a*c - b*sn);
    xs[base + i + half_dim] = __float2half(a*sn + b*c);
}

// Argmax per sequence: one block each, so a batch samples in one launch.
extern "C" __global__ void argmax_batch(
    const float* __restrict__ logits, unsigned int n,
    unsigned int* __restrict__ out, unsigned int batch)
{
    const unsigned int seq = blockIdx.x;
    if (seq >= batch) return;
    const float* ls = logits + (size_t)seq * n;
    const unsigned int tid = threadIdx.x, t = blockDim.x;

    float best = -INFINITY;
    unsigned int arg = 0;
    for (unsigned int i = tid; i < n; i += t) {
        if (ls[i] > best) { best = ls[i]; arg = i; }
    }
    __shared__ float sv[1024];
    __shared__ unsigned int si[1024];
    sv[tid] = best; si[tid] = arg;
    __syncthreads();
    for (unsigned int s = t >> 1; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) out[seq] = si[0];
}

extern "C" __global__ void rope_inplace(
    __half* __restrict__ x, unsigned int n_heads, unsigned int head_dim,
    const unsigned int* __restrict__ pos_ptr, float theta)
{
    const unsigned int pos = pos_ptr[0];
    const unsigned int half_dim = head_dim >> 1;
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_heads * half_dim) return;

    const unsigned int h = idx / half_dim, i = idx % half_dim;
    const float freq = __powf(theta, -(float)(2*i) / (float)head_dim);
    const float angle = (float)pos * freq;
    float c, s;
    __sincosf(angle, &s, &c);

    const unsigned int base = h * head_dim;
    const float a = __half2float(x[base + i]);
    const float b = __half2float(x[base + i + half_dim]);
    x[base + i]            = __float2half(a*c - b*s);
    x[base + i + half_dim] = __float2half(a*s + b*c);
}

// ---- KV cache write --------------------------------------------------

extern "C" __global__ void kv_write(
    const __half* __restrict__ k, const __half* __restrict__ v,
    __half* __restrict__ k_pages, __half* __restrict__ v_pages,
    const unsigned int* __restrict__ pos_ptr, unsigned int page_size,
    unsigned int n_kv_heads, unsigned int head_dim)
{
    const unsigned int pos = pos_ptr[0];
    const unsigned int n = n_kv_heads * head_dim;
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Identity block table: logical page == physical page.
    const size_t dst = ((size_t)pos / page_size * page_size + pos % page_size) * n + i;
    k_pages[dst] = k[i];
    v_pages[dst] = v[i];
}

// ---- paged attention -------------------------------------------------
//
// One block per (head, chunk) with an online softmax, then a merge pass.
//
// The Metal version used one threadgroup per head and was limited by
// threadgroup memory (16 KB of reduction slots allowed only two groups per
// core). An A100 has 48 KB per block and 108 SMs, but decode still gives
// only n_heads blocks, so splitting the sequence into chunks is what
// supplies enough parallelism here.

#define ATTN_MAX_HEAD_DIM 128

extern "C" __global__ void paged_attention_split(
    const __half* __restrict__ q,
    const __half* __restrict__ k_pages,
    const __half* __restrict__ v_pages,
    const unsigned int* __restrict__ block_table,
    float* __restrict__ part_acc,   // [head][chunk][head_dim]
    float* __restrict__ part_m,     // [head][chunk]
    float* __restrict__ part_l,
    AttnParams p, unsigned int n_chunks,
    const unsigned int* __restrict__ seq_len_ptr)
{
    const unsigned int seq_len = seq_len_ptr[0];
    const unsigned int head  = blockIdx.x;
    const unsigned int chunk = blockIdx.y;
    if (head >= p.n_heads || chunk >= n_chunks) return;

    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int hd = p.head_dim;
    const unsigned int per_chunk = (seq_len + n_chunks - 1) / n_chunks;
    const unsigned int start = chunk * per_chunk;
    const unsigned int end = min(start + per_chunk, seq_len);
    const size_t out_base = ((size_t)head * n_chunks + chunk) * hd;

    if (start >= end) {
        if (tid == 0) {
            part_m[head*n_chunks + chunk] = -INFINITY;
            part_l[head*n_chunks + chunk] = 0.0f;
            for (unsigned int d = 0; d < hd; ++d) part_acc[out_base + d] = 0.0f;
        }
        return;
    }

    const unsigned int group = p.n_heads / p.n_kv_heads;
    const unsigned int kv_head = head / group;
    const __half* qv = q + (size_t)head * hd;

    float m_i = -INFINITY, l_i = 0.0f;
    float acc[ATTN_MAX_HEAD_DIM];
    for (unsigned int d = 0; d < hd; ++d) acc[d] = 0.0f;

    for (unsigned int pos = start + tid; pos < end; pos += tcount) {
        const unsigned int page = block_table[pos / p.page_size];
        const unsigned int slot = pos % p.page_size;
        const size_t base = (((size_t)page * p.page_size + slot) * p.n_kv_heads + kv_head) * hd;

        float dot = 0.0f;
        const __half2* k2 = reinterpret_cast<const __half2*>(k_pages + base);
        const __half2* q2 = reinterpret_cast<const __half2*>(qv);
        for (unsigned int d = 0; d < hd/2; ++d) {
            const float2 kf = __half22float2(k2[d]);
            const float2 qf = __half22float2(q2[d]);
            dot = fmaf(qf.x, kf.x, fmaf(qf.y, kf.y, dot));
        }
        dot *= p.scale;

        const float m_new = fmaxf(m_i, dot);
        const float corr = __expf(m_i - m_new);
        const float w = __expf(dot - m_new);
        const __half2* v2 = reinterpret_cast<const __half2*>(v_pages + base);
        for (unsigned int d = 0; d < hd/2; ++d) {
            const float2 vf = __half22float2(v2[d]);
            acc[2*d]   = fmaf(acc[2*d],   corr, w*vf.x);
            acc[2*d+1] = fmaf(acc[2*d+1], corr, w*vf.y);
        }
        l_i = fmaf(l_i, corr, w);
        m_i = m_new;
    }

    // Merge threads within the block. Combining two online-softmax states
    // requires rescaling both to a common max; the operation is
    // associative, so any reduction order gives the same answer.
    __shared__ float sh_m[32], sh_l[32];
    __shared__ float sh_acc[32][ATTN_MAX_HEAD_DIM];
    const unsigned int nslots = min(tcount, 32u);
    for (unsigned int s = tid; s < 32; s += tcount) {
        sh_m[s] = -INFINITY; sh_l[s] = 0.0f;
        for (unsigned int d = 0; d < hd; ++d) sh_acc[s][d] = 0.0f;
    }
    __syncthreads();

    const unsigned int my = tid % nslots;
    const unsigned int rounds = (tcount + nslots - 1) / nslots;
    for (unsigned int r = 0; r < rounds; ++r) {
        if (tid / nslots == r) {
            const float m_old = sh_m[my];
            const float m_new = fmaxf(m_old, m_i);
            const float c_old = (m_old == -INFINITY) ? 0.0f : __expf(m_old - m_new);
            const float c_new = (m_i   == -INFINITY) ? 0.0f : __expf(m_i   - m_new);
            for (unsigned int d = 0; d < hd; ++d)
                sh_acc[my][d] = fmaf(sh_acc[my][d], c_old, acc[d]*c_new);
            sh_l[my] = fmaf(sh_l[my], c_old, l_i*c_new);
            sh_m[my] = m_new;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float m_f = -INFINITY, l_f = 0.0f;
        float out_acc[ATTN_MAX_HEAD_DIM];
        for (unsigned int d = 0; d < hd; ++d) out_acc[d] = 0.0f;
        for (unsigned int s = 0; s < nslots; ++s) {
            if (sh_m[s] == -INFINITY) continue;
            const float m_new = fmaxf(m_f, sh_m[s]);
            const float c_f = (m_f == -INFINITY) ? 0.0f : __expf(m_f - m_new);
            const float c_s = __expf(sh_m[s] - m_new);
            for (unsigned int d = 0; d < hd; ++d)
                out_acc[d] = fmaf(out_acc[d], c_f, sh_acc[s][d]*c_s);
            l_f = fmaf(l_f, c_f, sh_l[s]*c_s);
            m_f = m_new;
        }
        part_m[head*n_chunks + chunk] = m_f;
        part_l[head*n_chunks + chunk] = l_f;
        for (unsigned int d = 0; d < hd; ++d) part_acc[out_base + d] = out_acc[d];
    }
}

extern "C" __global__ void attention_merge(
    const float* __restrict__ part_acc,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    __half* __restrict__ out,
    AttnParams p, unsigned int n_chunks)
{
    const unsigned int head = blockIdx.x;
    if (head >= p.n_heads || threadIdx.x != 0) return;
    const unsigned int hd = p.head_dim;

    float m_f = -INFINITY, l_f = 0.0f;
    float acc[ATTN_MAX_HEAD_DIM];
    for (unsigned int d = 0; d < hd; ++d) acc[d] = 0.0f;

    for (unsigned int c = 0; c < n_chunks; ++c) {
        const float m_c = part_m[head*n_chunks + c];
        if (m_c == -INFINITY) continue;
        const float l_c = part_l[head*n_chunks + c];
        const size_t base = ((size_t)head*n_chunks + c) * hd;
        const float m_new = fmaxf(m_f, m_c);
        const float c_f = (m_f == -INFINITY) ? 0.0f : __expf(m_f - m_new);
        const float c_c = __expf(m_c - m_new);
        for (unsigned int d = 0; d < hd; ++d)
            acc[d] = fmaf(acc[d], c_f, part_acc[base+d]*c_c);
        l_f = fmaf(l_f, c_f, l_c*c_c);
        m_f = m_new;
    }

    __half* o = out + (size_t)head * hd;
    const float inv = (l_f > 0.0f) ? (1.0f / l_f) : 0.0f;
    for (unsigned int d = 0; d < hd; ++d) o[d] = __float2half(acc[d] * inv);
}

// ---- router ----------------------------------------------------------
//
// Softmax over ALL experts, then top-k of the probabilities.
// norm_topk_prob is FALSE for OLMoE: the selected weights are used as-is
// and sum to slightly under 1. Qwen3 sets it true, hence the flag.

// Router top-k.
//
// Measured 27.65 us per call, 1.33 ms per Qwen3 token -- as much as the
// entire gate+up matmul, for 512 bytes of logits. The cost was structural:
// k sequential passes, each ending with ONE thread scanning 128 shared
// slots while the other 127 waited at a barrier.
//
// This version gives each thread one expert and reduces with __shfl, so a
// pass is a warp reduction rather than a serial scan. With n_experts <=
// 1024 the whole selection is k warp reductions.
extern "C" __global__ void router_topk(
    const float* __restrict__ logits,
    unsigned int* __restrict__ out_experts,
    float* __restrict__ out_weights,
    unsigned int n_experts, unsigned int k, unsigned int norm_topk)
{
    const unsigned int tid = threadIdx.x, tcount = blockDim.x;

    // Each thread owns ONE expert. Launching fewer threads than experts
    // would silently drop the rest -- which produced correct output on
    // OLMoE (64 experts, 64 threads) and wrong output on Qwen3 (128
    // experts, 64 threads). The caller must launch at least n_experts.
    if (tcount < n_experts) {
        if (tid == 0) {
            for (unsigned int s = 0; s < k; ++s) {
                out_experts[s] = 0xFFFFFFFFu;   // poison, not silence
                out_weights[s] = 0.0f;
            }
        }
        return;
    }

    float my = (tid < n_experts) ? logits[tid] : -INFINITY;
    const unsigned int my_id = tid;

    // Stable softmax denominator over ALL experts, including unselected
    // ones -- the weight is softmax(logits)[expert], not exp(logit).
    float m = my;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, off));
    __shared__ float warp_m[32], warp_s[32];
    __shared__ float maxl_sh, denom_sh;
    const unsigned int lane = tid & 31, warp = tid >> 5;
    const unsigned int nwarps = (tcount + 31) >> 5;
    if (lane == 0) warp_m[warp] = m;
    __syncthreads();
    if (tid == 0) {
        float mm = -INFINITY;
        for (unsigned int i = 0; i < nwarps; ++i) mm = fmaxf(mm, warp_m[i]);
        maxl_sh = mm;
    }
    __syncthreads();
    const float maxl = maxl_sh;

    float e = (tid < n_experts) ? __expf(my - maxl) : 0.0f;
    float sum = e;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, off);
    if (lane == 0) warp_s[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (unsigned int i = 0; i < nwarps; ++i) t += warp_s[i];
        denom_sh = t;
    }
    __syncthreads();
    const float denom = denom_sh;

    // k rounds: pick the max, then mask it out. Each round is a warp
    // reduction carrying (value, index) rather than a serial scan.
    __shared__ float round_v[32];
    __shared__ unsigned int round_i[32];
    float cur = my;
    for (unsigned int s = 0; s < k; ++s) {
        float bv = cur;
        unsigned int bi = my_id;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, off);
            const unsigned int oi = __shfl_xor_sync(0xffffffff, bi, off);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if (lane == 0) { round_v[warp] = bv; round_i[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float v = -INFINITY; unsigned int idx = 0;
            for (unsigned int i = 0; i < nwarps; ++i) {
                if (round_v[i] > v) { v = round_v[i]; idx = round_i[i]; }
            }
            out_experts[s] = idx;
            out_weights[s] = __expf(v - maxl) / denom;
            round_i[0] = idx;
        }
        __syncthreads();
        // Mask the winner so the next round cannot pick it again.
        if (my_id == round_i[0]) cur = -INFINITY;
        __syncthreads();
    }

    if (norm_topk != 0 && tid == 0) {
        float t = 0.0f;
        for (unsigned int s = 0; s < k; ++s) t += out_weights[s];
        for (unsigned int s = 0; s < k; ++s) out_weights[s] /= t;
    }
}

// ---- small utilities -------------------------------------------------

extern "C" __global__ void cast_f32_f16(
    const float* __restrict__ src, __half* __restrict__ dst, unsigned int n)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

extern "C" __global__ void accum_scaled(
    __half* __restrict__ dst, const float* __restrict__ src,
    float w, unsigned int n)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(fmaf(w, src[i], __half2float(dst[i])));
}

extern "C" __global__ void argmax_kernel(
    const float* __restrict__ logits, unsigned int* __restrict__ out,
    unsigned int n)
{
    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    float best = -INFINITY; unsigned int bi = 0;
    for (unsigned int i = tid; i < n; i += tcount) {
        if (logits[i] > best) { best = logits[i]; bi = i; }
    }
    __shared__ float sh[1024];
    __shared__ unsigned int shi[1024];
    sh[tid] = best; shi[tid] = bi;
    __syncthreads();
    if (tid == 0) {
        float bv = -INFINITY; unsigned int b = 0;
        for (unsigned int i = 0; i < tcount; ++i) {
            if (sh[i] > bv) { bv = sh[i]; b = shi[i]; }
        }
        out[0] = b;
    }
}

// Copy the argmax result into the token slot and advance position.
//
// Closes the loop on device: without this the host would have to download
// the token and upload it again each step, which defeats graph replay.
extern "C" __global__ void advance_step(
    const unsigned int* __restrict__ next_tok,
    unsigned int* __restrict__ token,
    unsigned int* __restrict__ pos,
    unsigned int* __restrict__ seq_len,
    unsigned int* __restrict__ history,
    unsigned int prompt_len)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const unsigned int p = pos[0];
    history[p] = token[0];
    const unsigned int np = p + 1;
    pos[0] = np;
    seq_len[0] = np + 1;
    // During the prompt, feed the next prompt token; after it, feed the
    // model's own prediction.
    token[0] = (np < prompt_len) ? history[np] : next_tok[0];
}
