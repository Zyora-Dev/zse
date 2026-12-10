// Offset-addressed kernels, for running a compiled artifact.
//
// The checkpoint path gives every tensor its own allocation: 9,527 of them
// for OLMoE. An artifact uploads the whole weights section once and
// addresses tensors by byte offset into it.
//
// Same math as q4_mlx.cu / moe.cu, with pointer arguments replaced by
// (buffer, offset) pairs carried in a params struct.

#include <cuda_fp16.h>
#include <cstdint>

struct AttnFastParams {
    unsigned int n_heads;
    unsigned int n_kv_heads;
    unsigned int head_dim;
    unsigned int page_size;
    unsigned int max_pages;
    float scale;
    /// Attend only the last `window` tokens. 0 means full attention,
    /// which is every layer of every model but Gemma 2 and 3.
    unsigned int window;
    /// tanh cap on the attention logits: x/c -> tanh -> x*c, applied
    /// after the scale and before the softmax. 0 means no cap. Gemma 2
    /// uses 50.0; it is why HF disables SDPA for that family.
    float softcap;
};

struct OffQ4 {
    unsigned long long w;   // byte offsets into the weights buffer
    unsigned long long s;
    unsigned long long b;
    // Additive bias applied after the matvec, as f16, one per row.
    // Qwen2 carries these on q/k/v; most families do not. `has_bias`
    // rather than a sentinel offset, because 0 is a legal offset into
    // the weights buffer.
    unsigned long long bias;
    unsigned int rows;
    unsigned int cols;
    unsigned int group;
    unsigned int has_bias;
};

struct OffMoe {
    unsigned long long gw, gs, gb;
    unsigned long long uw, us, ub;
    unsigned long long dw, ds, db;
    unsigned int d_model, ffn_dim, group_size, n_active;
    unsigned int e_rows;   // rows per expert in gate/up
    unsigned int d_rows;   // rows per expert in down
};

// FFN activation. Llama-likes use SiLU; Gemma uses the tanh
// approximation of GeLU, which is what its weights were trained against --
// substituting exact erf-GeLU or SiLU shifts every FFN output slightly and
// the error compounds over layers.
__device__ __forceinline__ float ffn_act(float v, int gelu)
{
    if (gelu) {
        // 0.7978845608 = sqrt(2/pi)
        const float c = 0.7978845608028654f;
        const float inner = c * (v + 0.044715f * v * v * v);
        return 0.5f * v * (1.0f + tanhf(inner));
    }
    return v / (1.0f + __expf(-v));
}

__device__ __forceinline__ float q4_dot8_off(
    unsigned int word, const __half* xp, float s, float b)
{
    const __half2* x2 = reinterpret_cast<const __half2*>(xp);
    float nx = 0.0f, sx = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 f = __half22float2(x2[k]);
        const float a0 = (float)((word >> (8*k))     & 0xF);
        const float a1 = (float)((word >> (8*k + 4)) & 0xF);
        nx += a0 * f.x + a1 * f.y;
        sx += f.x + f.y;
    }
    return fmaf(s, nx, b * sx);
}

// SCALAR weight loads, not uint4.
//
// An ablation on the real Qwen3 shape measured, against the 1607 GB/s
// roofline:
//
//   load only            1293 GB/s   80%   <- memory itself is fine
//   + unpack and scale    776 GB/s   48%
//   + dot, uint4 loads    287 GB/s   18%
//   + dot, scalar loads   580 GB/s   36%   <- 2x faster
//
// Loading four weight words at once forces each thread to then visit four
// separate activation windows at x + (v<<3) with v = q*4 + j. Those reads
// jump, so the warp stops coalescing on the activations. One word per
// thread keeps consecutive threads reading consecutive activation chunks.
//
// The same uint4 change was tried on the Metal backend and gained exactly
// nothing there either; this measurement explains why.
extern "C" __global__ void q4_matvec_off(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x,
    float* __restrict__ out,
    OffQ4 p)
{
    const unsigned int row = blockIdx.x;
    if (row >= p.rows) return;

    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int groups_per_row = p.cols / p.group;
    const unsigned int words_per_group = p.group >> 3;

    const unsigned int* wr =
        reinterpret_cast<const unsigned int*>(weights + p.w)
        + (size_t)row * words_per_row;
    const __half* sc = reinterpret_cast<const __half*>(weights + p.s)
                     + (size_t)row * groups_per_row;
    const __half* bi = reinterpret_cast<const __half*>(weights + p.b)
                     + (size_t)row * groups_per_row;

    float acc = 0.0f;
    for (unsigned int v = tid; v < words_per_row; v += tcount) {
        const unsigned int word = wr[v];
        const unsigned int g = v / words_per_group;
        const __half* xp = x + (v << 3);
        acc += q4_dot8_off(word, xp, __half2float(sc[g]), __half2float(bi[g]));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float warp_sums[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) warp_sums[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const unsigned int nw = (tcount + 31) >> 5;
        float t = 0.0f;
        for (unsigned int i = 0; i < nw; ++i) t += warp_sums[i];
        // Qwen2's learned q/k/v bias. Added in float before the cast,
        // so it is not rounded twice.
        if (p.has_bias) {
            t += __half2float(
                reinterpret_cast<const __half*>(weights + p.bias)[row]);
        }
        out[row] = t;
    }
}

// Embedding lookup for a checkpoint that leaves `embed_tokens` in full
// precision while quantising everything else -- a common MLX layout, e.g.
// TinyLlama-1.1B. The row is already __half after the compiler's BF16
// conversion, so this is a copy rather than a dequantise.
extern "C" __global__ void embed_lookup_f16(
    const unsigned char* __restrict__ weights,
    __half* __restrict__ out,
    unsigned long long w_off, unsigned int cols,
    const unsigned int* __restrict__ token_ptr)
{
    const unsigned int token = token_ptr[0];
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cols) return;
    const __half* w = reinterpret_cast<const __half*>(weights + w_off);
    out[i] = w[(size_t)token * cols + i];
}

extern "C" __global__ void embed_lookup_off(
    const unsigned char* __restrict__ weights,
    __half* __restrict__ out,
    OffQ4 p,
    const unsigned int* __restrict__ token_ptr)
{
    const unsigned int token = token_ptr[0];
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.cols) return;
    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int groups_per_row = p.cols / p.group;
    const unsigned int* w = reinterpret_cast<const unsigned int*>(weights + p.w);
    const __half* sc = reinterpret_cast<const __half*>(weights + p.s);
    const __half* bi = reinterpret_cast<const __half*>(weights + p.b);
    const unsigned int word = w[(size_t)token * words_per_row + (i >> 3)];
    const unsigned int nib = (word >> (4 * (i & 7))) & 0xF;
    const size_t g = (size_t)token * groups_per_row + i / p.group;
    out[i] = __float2half((float)nib * __half2float(sc[g]) + __half2float(bi[g]));
}

extern "C" __global__ void rmsnorm_off(
    const __half* __restrict__ x,
    const unsigned char* __restrict__ weights,
    __half* __restrict__ out,
    unsigned long long w_off, unsigned int d, float eps)
{
    const __half* weight = reinterpret_cast<const __half*>(weights + w_off);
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

// RMSNorm for checkpoints whose norm weights are stored centred on zero.
//
// Gemma trains `w` around 0 and applies `(1 + w)`; Llama trains it around
// 1 and applies `w`. Reading Gemma's weights the Llama way multiplies the
// activations by roughly zero, and the model emits noise rather than
// failing -- which is why this is a separate kernel and a recorded flag
// rather than something inferred at run time.
extern "C" __global__ void rmsnorm_off1(
    const __half* __restrict__ x,
    const unsigned char* __restrict__ weights,
    __half* __restrict__ out,
    unsigned long long w_off, unsigned int d, float eps)
{
    const __half* weight = reinterpret_cast<const __half*>(weights + w_off);
    const unsigned int tid = threadIdx.x, n = blockDim.x;
    float sum = 0.0f;
    for (unsigned int i = tid; i < d; i += n) {
        const float v = __half2float(x[i]);
        sum = fmaf(v, v, sum);
    }
    __shared__ float partial[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    __shared__ float scale_sh;
    if (tid == 0) {
        float t = 0.0f;
        const unsigned int nw = (n + 31) >> 5;
        for (unsigned int i = 0; i < nw; ++i) t += partial[i];
        scale_sh = rsqrtf(t / (float)d + eps);
    }
    __syncthreads();
    const float s = scale_sh;
    for (unsigned int i = tid; i < d; i += n) {
        out[i] = __float2half(__half2float(x[i]) * s
                              * (1.0f + __half2float(weight[i])));
    }
}

// Scale the embedding by sqrt(d_model), in place.
//
// Gemma folds this into the embedding lookup. Kept separate here so the
// shared lookup kernel stays identical for every model.
extern "C" __global__ void scale_embed(
    __half* __restrict__ x, unsigned int d, float mul)
{
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < d; i += gridDim.x * blockDim.x) {
        x[i] = __float2half(__half2float(x[i]) * mul);
    }
}

// Zero-copy variant: each slot's nine base addresses come from
// `bases`, so an expert may live in VRAM or in host memory and the
// kernel does not care which. `resolve_expert_bases` fills it.
//
// The row index drops the `expert * e_rows` term entirely: a base
// already points at that expert's rows, which is what lets a host
// address and a pool slot be used interchangeably.
extern "C" __global__ void moe_gate_up_zc(
    const unsigned long long* __restrict__ bases,
    const __half* __restrict__ x,
    __half* __restrict__ acts,
    OffMoe p,
    int gelu)
{
    const unsigned int row  = blockIdx.x;
    const unsigned int slot = blockIdx.y;
    if (row >= p.ffn_dim || slot >= p.n_active) return;

    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.d_model >> 3;
    const unsigned int groups_per_row = p.d_model / p.group_size;
    const unsigned int words_per_group = p.group_size >> 3;

    const unsigned long long* b = bases + (size_t)slot * 9;
    const unsigned int* wg =
        reinterpret_cast<const unsigned int*>(b[0]) + (size_t)row * words_per_row;
    const __half* sg = reinterpret_cast<const __half*>(b[1]) + (size_t)row * groups_per_row;
    const __half* bg = reinterpret_cast<const __half*>(b[2]) + (size_t)row * groups_per_row;
    const unsigned int* wu =
        reinterpret_cast<const unsigned int*>(b[3]) + (size_t)row * words_per_row;
    const __half* su = reinterpret_cast<const __half*>(b[4]) + (size_t)row * groups_per_row;
    const __half* bu = reinterpret_cast<const __half*>(b[5]) + (size_t)row * groups_per_row;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (unsigned int v = tid; v < words_per_row; v += tcount) {
        const unsigned int g = v / words_per_group;
        const __half* xp = x + (v << 3);
        acc_g += q4_dot8_off(wg[v], xp, __half2float(sg[g]), __half2float(bg[g]));
        acc_u += q4_dot8_off(wu[v], xp, __half2float(su[g]), __half2float(bu[g]));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xffffffff, acc_g, off);
        acc_u += __shfl_down_sync(0xffffffff, acc_u, off);
    }
    __shared__ float gs_sh[32], us_sh[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { gs_sh[warp] = acc_g; us_sh[warp] = acc_u; }
    __syncthreads();
    if (tid == 0) {
        float tg = 0.0f, tu = 0.0f;
        const unsigned int nw = (tcount + 31) >> 5;
        for (unsigned int i = 0; i < nw; ++i) { tg += gs_sh[i]; tu += us_sh[i]; }
        acts[(size_t)slot * p.ffn_dim + row] = __float2half(ffn_act(tg, gelu) * tu);
    }
}

// Down projection, zero-copy. Bases 6,7,8 are down's weights, scales
// and biases.
// Two rows per block, matching `moe_down_off`. A down row is half the
// length of a gate_up row, so a block handling one row has too little
// sequential work to cover its own loads. The first zero-copy version
// did one row per block and measured 84.3 tok/s against 134.7 with
// every expert resident -- a 1.6x loss with no streaming involved.
extern "C" __global__ void moe_down_zc(
    const unsigned long long* __restrict__ bases,
    const __half* __restrict__ acts,
    float* __restrict__ partials,
    OffMoe p)
{
    const unsigned int row0 = blockIdx.x * 2;
    const unsigned int slot = blockIdx.y;
    if (row0 >= p.d_model || slot >= p.n_active) return;

    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.ffn_dim >> 3;
    const unsigned int groups_per_row = p.ffn_dim / p.group_size;
    const unsigned int words_per_group = p.group_size >> 3;

    const unsigned long long* b = bases + (size_t)slot * 9;
    const unsigned int* wbase = reinterpret_cast<const unsigned int*>(b[6]);
    const __half* sbase = reinterpret_cast<const __half*>(b[7]);
    const __half* bbase = reinterpret_cast<const __half*>(b[8]);
    const __half* a = acts + (size_t)slot * p.ffn_dim;

    __shared__ float sh[2][32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    const unsigned int nw = (tcount + 31) >> 5;

    #pragma unroll
    for (unsigned int k = 0; k < 2; ++k) {
        const unsigned int row = row0 + k;
        if (row >= p.d_model) break;
        const unsigned int* wd = wbase + (size_t)row * words_per_row;
        const __half* sd = sbase + (size_t)row * groups_per_row;
        const __half* bd = bbase + (size_t)row * groups_per_row;

        float acc = 0.0f;
        for (unsigned int v = tid; v < words_per_row; v += tcount) {
            const unsigned int g = v / words_per_group;
            acc += q4_dot8_off(wd[v], a + (v << 3), __half2float(sd[g]), __half2float(bd[g]));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
        if (lane == 0) sh[k][warp] = acc;
    }
    __syncthreads();

    if (tid < 2) {
        const unsigned int row = row0 + tid;
        if (row < p.d_model) {
            float t = 0.0f;
            for (unsigned int i = 0; i < nw; ++i) t += sh[tid][i];
            partials[(size_t)slot * p.d_model + row] = t;
        }
    }
}

extern "C" __global__ void moe_gate_up_off(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x,
    const unsigned int* __restrict__ sel,
    __half* __restrict__ acts,
    OffMoe p,
    // 0 = SiLU, 1 = GeLU(tanh). A trailing scalar rather than a field in
    // OffMoe, so the struct layout the other kernels share is unchanged.
    int gelu)
{
    const unsigned int row  = blockIdx.x;
    const unsigned int slot = blockIdx.y;
    if (row >= p.ffn_dim || slot >= p.n_active) return;

    const unsigned int expert = sel[slot];
    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.d_model >> 3;
    const unsigned int groups_per_row = p.d_model / p.group_size;
    const unsigned int words_per_group = p.group_size >> 3;

    // TRIED AND REVERTED: staging the activations in shared memory.
    //
    // Every block in a layer reads the same d_model activations, so the
    // arithmetic looked compelling: 6144 blocks x 4 KB = 25.2 MB of
    // activation reads against 14.2 MB of weights.
    //
    // Measured 126.5 -> 110.4 tok/s. The staging loop costs more than it
    // saves: a block loads all 2048 activations to do 256 words of work,
    // which at 64 threads is 32 staging loads per thread for 4 words of
    // real work. The activations were already resident in L2 from the
    // other 6143 blocks reading them.
    //
    // Scalar loads: uint4 on the weights makes each thread visit four
    // separate activation windows, which stops the warp coalescing on the
    // activations. Measured 287 vs 580 GB/s on the same shape.
    const size_t wrow = (size_t)expert * p.e_rows + row;
    const unsigned int* wg =
        reinterpret_cast<const unsigned int*>(weights + p.gw) + wrow*words_per_row;
    const unsigned int* wu =
        reinterpret_cast<const unsigned int*>(weights + p.uw) + wrow*words_per_row;
    const __half* sg = reinterpret_cast<const __half*>(weights + p.gs) + wrow*groups_per_row;
    const __half* bg = reinterpret_cast<const __half*>(weights + p.gb) + wrow*groups_per_row;
    const __half* su = reinterpret_cast<const __half*>(weights + p.us) + wrow*groups_per_row;
    const __half* bu = reinterpret_cast<const __half*>(weights + p.ub) + wrow*groups_per_row;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (unsigned int v = tid; v < words_per_row; v += tcount) {
        const unsigned int g = v / words_per_group;
        const __half* xp = x + (v << 3);
        acc_g += q4_dot8_off(wg[v], xp, __half2float(sg[g]), __half2float(bg[g]));
        acc_u += q4_dot8_off(wu[v], xp, __half2float(su[g]), __half2float(bu[g]));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xffffffff, acc_g, off);
        acc_u += __shfl_down_sync(0xffffffff, acc_u, off);
    }
    __shared__ float gs_sh[32], us_sh[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { gs_sh[warp] = acc_g; us_sh[warp] = acc_u; }
    __syncthreads();
    if (tid == 0) {
        const unsigned int nw = (tcount + 31) >> 5;
        float tg = 0.0f, tu = 0.0f;
        for (unsigned int i = 0; i < nw; ++i) { tg += gs_sh[i]; tu += us_sh[i]; }
        acts[(size_t)slot * p.ffn_dim + row] =
            __float2half(ffn_act(tg, gelu) * tu);
    }
}

extern "C" __global__ void moe_down_off(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ acts,
    const unsigned int* __restrict__ sel,
    float* __restrict__ parts,
    OffMoe p)
{
    const unsigned int row0 = blockIdx.x << 1;
    const unsigned int slot = blockIdx.y;
    if (row0 >= p.d_model || slot >= p.n_active) return;
    const bool have1 = (row0 + 1) < p.d_model;

    const unsigned int expert = sel[slot];
    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.ffn_dim >> 3;
    const unsigned int groups_per_row = p.ffn_dim / p.group_size;
    const unsigned int words_per_group = p.group_size >> 3;

    const size_t wrow = (size_t)expert * p.d_rows + row0;
    const unsigned int* wd =
        reinterpret_cast<const unsigned int*>(weights + p.dw) + wrow*words_per_row;
    const unsigned int* wd1 = wd + words_per_row;
    const __half* sd  = reinterpret_cast<const __half*>(weights + p.ds) + wrow*groups_per_row;
    const __half* bd  = reinterpret_cast<const __half*>(weights + p.db) + wrow*groups_per_row;
    const __half* sd1 = sd + groups_per_row;
    const __half* bd1 = bd + groups_per_row;
    const __half* a = acts + (size_t)slot * p.ffn_dim;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (unsigned int v = tid; v < words_per_row; v += tcount) {
        const unsigned int g = v / words_per_group;
        const __half* ap = a + (v << 3);
        acc0 += q4_dot8_off(wd[v], ap, __half2float(sd[g]), __half2float(bd[g]));
        if (have1) {
            acc1 += q4_dot8_off(wd1[v], ap, __half2float(sd1[g]), __half2float(bd1[g]));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffff, acc0, off);
        acc1 += __shfl_down_sync(0xffffffff, acc1, off);
    }
    __shared__ float s0[32], s1[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { s0[warp] = acc0; s1[warp] = acc1; }
    __syncthreads();
    if (tid == 0) {
        const unsigned int nw = (tcount + 31) >> 5;
        float t0 = 0.0f, t1 = 0.0f;
        for (unsigned int i = 0; i < nw; ++i) { t0 += s0[i]; t1 += s1[i]; }
        parts[(size_t)slot * p.d_model + row0] = t0;
        if (have1) parts[(size_t)slot * p.d_model + row0 + 1] = t1;
    }
}


// Per-head RMSNorm, for families whose q/k norm weight is [head_dim]
// rather than [n_heads * head_dim].
//
// OLMoE norms the whole projection with a 2048-length weight; Qwen3 norms
// each of its 32 heads independently with a 128-length weight. Applying
// the OLMoE form to Qwen3 computes one mean-square over all 4096 values
// instead of 32 separate ones, and reads the 128-element weight far out of
// bounds. The artifact loads, the model runs, and every token comes out 0.
//
// One block per head. The weight is shared across heads.
extern "C" __global__ void rmsnorm_heads_off(
    const __half* __restrict__ x,
    const unsigned char* __restrict__ weights,
    __half* __restrict__ out,
    unsigned long long w_off,
    unsigned int n_heads, unsigned int head_dim, float eps)
{
    const unsigned int head = blockIdx.x;
    if (head >= n_heads) return;

    const __half* weight = reinterpret_cast<const __half*>(weights + w_off);
    const __half* xh = x + (size_t)head * head_dim;
    __half* oh = out + (size_t)head * head_dim;

    const unsigned int tid = threadIdx.x, n = blockDim.x;
    float sum = 0.0f;
    for (unsigned int i = tid; i < head_dim; i += n) {
        const float v = __half2float(xh[i]);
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
        scale_sh = rsqrtf(t / (float)head_dim + eps);
    }
    __syncthreads();

    const float s = scale_sh;
    for (unsigned int i = tid; i < head_dim; i += n) {
        oh[i] = __float2half(__half2float(xh[i]) * s * __half2float(weight[i]));
    }
}


// Fast paged attention for decode.
//
// Two problems had to be fixed together, and fixing either alone makes
// things worse at one end of the context range.
//
// OCCUPANCY. The original gave every thread a `float acc[128]` and used a
// 32x128 float shared buffer: 32 KB of registers and 16 KB of shared per
// block, which on an A100 caps occupancy at a handful of blocks per SM. It
// measured 268 us per layer against a 0.3 us bandwidth floor and was 67%
// of a whole Qwen3 token.
//
// PARALLELISM. Decode has one query, so a kernel with one block per head
// dispatches only n_heads blocks. On 108 SMs that is starvation, and the
// single block then walks the entire sequence serially. Measured: a
// one-block-per-head version was 1.9x FASTER at ctx 128 and 4x SLOWER at
// ctx 2048.
//
// This version does both: one thread per output dimension (so the
// accumulator is one register and shared state is one float), and the
// sequence split into chunks so there are n_heads * n_chunks blocks. Each
// chunk emits a partial online-softmax state; `attention_merge_fast`
// combines them, which is exact because the merge is associative.
extern "C" __global__ void paged_attention_fast(
    const __half* __restrict__ q,
    const __half* __restrict__ k_pages,
    const __half* __restrict__ v_pages,
    const unsigned int* __restrict__ block_table,
    float* __restrict__ part_acc,    // [head][chunk][head_dim]
    float* __restrict__ part_m,      // [head][chunk]
    float* __restrict__ part_l,
    AttnFastParams p,
    unsigned int n_chunks,
    const unsigned int* __restrict__ seq_len_ptr)
{
    const unsigned int head  = blockIdx.x;
    const unsigned int chunk = blockIdx.y;
    if (head >= p.n_heads || chunk >= n_chunks) return;

    const unsigned int d = threadIdx.x;
    const unsigned int hd = p.head_dim;
    if (d >= hd) return;

    const unsigned int len = seq_len_ptr[0];
    const unsigned int first =
        (p.window != 0 && len > p.window) ? (len - p.window) : 0u;
    const unsigned int span = len - first;
    const unsigned int per_chunk = (span + n_chunks - 1) / n_chunks;
    const unsigned int start = first + chunk * per_chunk;
    const unsigned int end = min(start + per_chunk, len);
    const size_t out_base = ((size_t)head * n_chunks + chunk) * hd;

    if (start >= end) {
        part_acc[out_base + d] = 0.0f;
        if (d == 0) {
            part_m[head * n_chunks + chunk] = -INFINITY;
            part_l[head * n_chunks + chunk] = 0.0f;
        }
        return;
    }

    const unsigned int group = p.n_heads / p.n_kv_heads;
    const unsigned int kv_head = head / group;
    const float qd = __half2float(q[(size_t)head * hd + d]);

    // Only the dot product crosses threads; the running max and sum are
    // identical in every thread so each keeps its own register copy.
    __shared__ float sh_dot;
    __shared__ float warp_dot[8];

    float acc = 0.0f;
    float m_i = -INFINITY, l_i = 0.0f;
    const unsigned int lane = d & 31, warp = d >> 5;
    const unsigned int nwarps = (hd + 31) >> 5;

    for (unsigned int pos = start; pos < end; ++pos) {
        const unsigned int page = block_table[pos / p.page_size];
        const unsigned int slot = pos % p.page_size;
        const size_t base =
            (((size_t)page * p.page_size + slot) * p.n_kv_heads + kv_head) * hd;

        float prod = qd * __half2float(k_pages[base + d]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            prod += __shfl_down_sync(0xffffffff, prod, off);
        if (lane == 0) warp_dot[warp] = prod;
        __syncthreads();
        if (d == 0) {
            float t = 0.0f;
            for (unsigned int i = 0; i < nwarps; ++i) t += warp_dot[i];
            float sc = t * p.scale;
            // Gemma 2's tanh cap, after the scale and before the
            // softmax. Absent elsewhere, so a zero cap skips it.
            if (p.softcap != 0.0f) sc = p.softcap * tanhf(sc / p.softcap);
            sh_dot = sc;
        }
        __syncthreads();

        const float dot = sh_dot;
        const float m_new = fmaxf(m_i, dot);
        const float corr = __expf(m_i - m_new);
        const float w = __expf(dot - m_new);
        acc = fmaf(acc, corr, w * __half2float(v_pages[base + d]));
        l_i = fmaf(l_i, corr, w);
        m_i = m_new;
        __syncthreads();
    }

    part_acc[out_base + d] = acc;
    if (d == 0) {
        part_m[head * n_chunks + chunk] = m_i;
        part_l[head * n_chunks + chunk] = l_i;
    }
}

// Merge the per-chunk partial states. One thread per output dimension, so
// this is as cheap as the main kernel.
extern "C" __global__ void attention_merge_fast(
    const float* __restrict__ part_acc,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    __half* __restrict__ out,
    AttnFastParams p,
    unsigned int n_chunks)
{
    const unsigned int head = blockIdx.x;
    const unsigned int d = threadIdx.x;
    if (head >= p.n_heads || d >= p.head_dim) return;
    const unsigned int hd = p.head_dim;

    float m_f = -INFINITY, l_f = 0.0f, acc = 0.0f;
    for (unsigned int c = 0; c < n_chunks; ++c) {
        const float m_c = part_m[head * n_chunks + c];
        if (m_c == -INFINITY) continue;
        const float l_c = part_l[head * n_chunks + c];
        const float v = part_acc[((size_t)head * n_chunks + c) * hd + d];
        const float m_new = fmaxf(m_f, m_c);
        const float c_f = (m_f == -INFINITY) ? 0.0f : __expf(m_f - m_new);
        const float c_c = __expf(m_c - m_new);
        acc = fmaf(acc, c_f, v * c_c);
        l_f = fmaf(l_f, c_f, l_c * c_c);
        m_f = m_new;
    }
    const float inv = (l_f > 0.0f) ? (1.0f / l_f) : 0.0f;
    out[(size_t)head * hd + d] = __float2half(acc * inv);
}


// Matvec writing __half directly.
//
// The runtime ran q4_matvec_off into an f32 buffer and then launched a
// separate cast kernel to make it f16 for the next stage: 144 extra
// launches per Qwen3 token at ~8 us each, 1.18 ms, to move 4 KB. The cast
// is a single instruction at the end of a reduction that has already
// happened, so it belongs inside the kernel.
// Batched matvec: one weight row read, B activation vectors dotted
// against it.
//
// This is where batching pays. Decode at B=1 runs at 14% of the A100's
// roofline because 812 launches per token at 4-24 us each dominate the
// 1.65 GB a token actually reads. The same launch now serves B
// sequences, and the weight row -- the expensive operand -- is read
// once for all of them.
//
// `blockIdx.y` is the sequence. Activations and outputs are strided by
// `p.batch_stride` elements, so a caller with one sequence passes
// batch=1 and gets the original kernel's behaviour.

// ---------------------------------------------------------------------
// Batched variants.
//
// Built for concurrency rather than throughput: a measured 1.35x at
// batch 32 on the matvec, which is occupancy rather than amortised
// launches. What batching buys a server is that one GPU serves many
// users at bounded latency, and that a finished sequence frees its slot
// immediately instead of the batch waiting for its slowest member.
//
// Convention throughout: `blockIdx.y` (or the high bits of a flat index)
// is the sequence, and every per-token buffer is strided by its own
// element count. A caller with one sequence passes batch = 1 and gets
// the single-sequence behaviour exactly.
// ---------------------------------------------------------------------

// MoE gate/up across a batch. Grid is (ffn_row, slot, seq).
//
// Each sequence routes to its own experts, so `sel` is strided: the
// selections for sequence s live at sel[s * n_active ..]. The weight
// read is NOT shared across sequences unless they happen to pick the
// same expert, which is why batching helps MoE less than it helps a
// dense model.
// Gate+up over a TILE of sequences, reading each weight word once.
//
// moe_gate_up_batch below takes one sequence per block (blockIdx.z), so
// every sequence re-reads and re-dequantises the same weight row. On a
// dense 7B at batch 32 that is 2.8 GB of weights read 32 times -- 90 GB
// per step against an A100's ~2 TB/s, which is the 45 ms floor under a
// measured 183 ms p50, and the whole reason throughput was flat in the
// batch dimension (batch 1 -> 32 gained 1.4x where vLLM gained 22x).
//
// This is the same trick q4_gemm_batch_h already uses on the attention
// projections: load the word once, dequantise once, and accumulate it
// against FFN_TILE sequences' activations. The weight traffic becomes
// independent of the tile width, so the batch dimension costs
// arithmetic rather than bandwidth.
// Measured on the path this kernel actually runs on. It only runs
// below the cuBLAS gate, so the sweep must hold cuBLAS off or it
// measures a mixture of two paths and reports the wrong winner --
// which is exactly what an earlier version of this comment did, and
// it concluded 1.
//
// Mistral-7B, cuBLAS off, tok/s:
//
//   FFN_TILE   b1      b2      b3
//          1  119.7   137.0   144.7
//          2  119.4   176.8   174.9
//          4  119.4   176.5   207.4   <- best
//          8  119.3   167.0   194.0
//         16  119.3   154.5   181.0   <- what it was
//
// 43% at batch 3. Batch 1 is flat because there is nothing to batch.
// Both ends lose: a wide tile holds more accumulators per thread than
// the register file wants, and a narrow one gives up the weight reuse
// the kernel exists for.
#ifndef FFN_TILE
#define FFN_TILE 4
#endif

extern "C" __global__ void moe_gate_up_tile(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x,
    const unsigned int* __restrict__ sel,
    __half* __restrict__ acts,
    OffMoe p,
    int gelu,
    unsigned int batch)
{
    const unsigned int row  = blockIdx.x;
    const unsigned int slot = blockIdx.y;
    const unsigned int base = blockIdx.z * FFN_TILE;
    if (row >= p.ffn_dim || slot >= p.n_active || base >= batch) return;
    const unsigned int n = min((unsigned int)FFN_TILE, batch - base);

    // The tile shares one weight row only when every sequence in it
    // picked the same expert. A dense model has n_active == 1 and
    // expert 0 for all, which is the case this kernel is for; an MoE
    // batch whose experts differ falls back to the per-sequence kernel
    // on the host side.
    const unsigned int expert = sel[(size_t)base * p.n_active + slot];

    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.d_model >> 3;
    const unsigned int groups_per_row = p.d_model / p.group_size;
    const unsigned int words_per_group = p.group_size >> 3;

    const size_t wrow = (size_t)expert * p.e_rows + row;
    const unsigned int* wg =
        reinterpret_cast<const unsigned int*>(weights + p.gw) + wrow*words_per_row;
    const unsigned int* wu =
        reinterpret_cast<const unsigned int*>(weights + p.uw) + wrow*words_per_row;
    const __half* sg = reinterpret_cast<const __half*>(weights + p.gs) + wrow*groups_per_row;
    const __half* bg = reinterpret_cast<const __half*>(weights + p.gb) + wrow*groups_per_row;
    const __half* su = reinterpret_cast<const __half*>(weights + p.us) + wrow*groups_per_row;
    const __half* bu = reinterpret_cast<const __half*>(weights + p.ub) + wrow*groups_per_row;

    float acc_g[FFN_TILE], acc_u[FFN_TILE];
    #pragma unroll
    for (int j = 0; j < FFN_TILE; ++j) { acc_g[j] = 0.0f; acc_u[j] = 0.0f; }

    for (unsigned int v = tid; v < words_per_row; v += tcount) {
        const unsigned int g = v / words_per_group;
        // ONE load and one dequantise, reused across the tile.
        const unsigned int gw_ = wg[v];
        const unsigned int uw_ = wu[v];
        const float sgv = __half2float(sg[g]), bgv = __half2float(bg[g]);
        const float suv = __half2float(su[g]), buv = __half2float(bu[g]);
        for (unsigned int j = 0; j < n; ++j) {
            const __half* xp = x + (size_t)(base + j) * p.d_model + (v << 3);
            acc_g[j] += q4_dot8_off(gw_, xp, sgv, bgv);
            acc_u[j] += q4_dot8_off(uw_, xp, suv, buv);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int j = 0; j < FFN_TILE; ++j) {
            acc_g[j] += __shfl_down_sync(0xffffffff, acc_g[j], off);
            acc_u[j] += __shfl_down_sync(0xffffffff, acc_u[j], off);
        }
    }
    __shared__ float gs_sh[32][FFN_TILE], us_sh[32][FFN_TILE];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < FFN_TILE; ++j) { gs_sh[warp][j] = acc_g[j]; us_sh[warp][j] = acc_u[j]; }
    }
    __syncthreads();
    if (tid < n) {
        const unsigned int j = tid;
        float tg = 0.0f, tu = 0.0f;
        const unsigned int nw = (tcount + 31) >> 5;
        for (unsigned int i = 0; i < nw; ++i) { tg += gs_sh[i][j]; tu += us_sh[i][j]; }
        acts[((size_t)(base + j) * p.n_active + slot) * p.ffn_dim + row] =
            __float2half(ffn_act(tg, gelu) * tu);
    }
}

extern "C" __global__ void moe_gate_up_batch(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x,
    const unsigned int* __restrict__ sel,
    __half* __restrict__ acts,
    OffMoe p,
    int gelu,
    unsigned int batch)
{
    const unsigned int row  = blockIdx.x;
    const unsigned int slot = blockIdx.y;
    const unsigned int seq  = blockIdx.z;
    if (row >= p.ffn_dim || slot >= p.n_active || seq >= batch) return;

    const unsigned int expert = sel[(size_t)seq * p.n_active + slot];
    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.d_model >> 3;
    const unsigned int groups_per_row = p.d_model / p.group_size;
    const unsigned int words_per_group = p.group_size >> 3;

    const size_t wrow = (size_t)expert * p.e_rows + row;
    const unsigned int* wg =
        reinterpret_cast<const unsigned int*>(weights + p.gw) + wrow*words_per_row;
    const unsigned int* wu =
        reinterpret_cast<const unsigned int*>(weights + p.uw) + wrow*words_per_row;
    const __half* sg = reinterpret_cast<const __half*>(weights + p.gs) + wrow*groups_per_row;
    const __half* bg = reinterpret_cast<const __half*>(weights + p.gb) + wrow*groups_per_row;
    const __half* su = reinterpret_cast<const __half*>(weights + p.us) + wrow*groups_per_row;
    const __half* bu = reinterpret_cast<const __half*>(weights + p.ub) + wrow*groups_per_row;
    const __half* xs = x + (size_t)seq * p.d_model;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (unsigned int v = tid; v < words_per_row; v += tcount) {
        const unsigned int g = v / words_per_group;
        const __half* xp = xs + (v << 3);
        acc_g += q4_dot8_off(wg[v], xp, __half2float(sg[g]), __half2float(bg[g]));
        acc_u += q4_dot8_off(wu[v], xp, __half2float(su[g]), __half2float(bu[g]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xffffffff, acc_g, off);
        acc_u += __shfl_down_sync(0xffffffff, acc_u, off);
    }
    __shared__ float gs_sh[32], us_sh[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { gs_sh[warp] = acc_g; us_sh[warp] = acc_u; }
    __syncthreads();
    if (tid == 0) {
        float tg = 0.0f, tu = 0.0f;
        const unsigned int nw = (tcount + 31) >> 5;
        for (unsigned int i = 0; i < nw; ++i) { tg += gs_sh[i]; tu += us_sh[i]; }
        acts[((size_t)seq * p.n_active + slot) * p.ffn_dim + row] =
            __float2half(ffn_act(tg, gelu) * tu);
    }
}

// MoE down projection across a batch, two rows per block as the
// single-sequence version does.
// Down-projection over a TILE of sequences, same reason as
// moe_gate_up_tile: one weight load serves the whole tile instead of
// one sequence. One row per block here rather than two, because the
// per-sequence accumulators already cost registers.
extern "C" __global__ void moe_down_tile(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ acts,
    const unsigned int* __restrict__ sel,
    float* __restrict__ partials,
    OffMoe p,
    unsigned int batch)
{
    const unsigned int row  = blockIdx.x;
    const unsigned int slot = blockIdx.y;
    const unsigned int base = blockIdx.z * FFN_TILE;
    if (row >= p.d_model || slot >= p.n_active || base >= batch) return;
    const unsigned int n = min((unsigned int)FFN_TILE, batch - base);

    const unsigned int expert = sel[(size_t)base * p.n_active + slot];
    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.ffn_dim >> 3;
    const unsigned int groups_per_row = p.ffn_dim / p.group_size;
    const unsigned int words_per_group = p.group_size >> 3;

    const size_t wrow = (size_t)expert * p.d_rows + row;
    const unsigned int* wd =
        reinterpret_cast<const unsigned int*>(weights + p.dw) + wrow*words_per_row;
    const __half* sd = reinterpret_cast<const __half*>(weights + p.ds) + wrow*groups_per_row;
    const __half* bd = reinterpret_cast<const __half*>(weights + p.db) + wrow*groups_per_row;

    float acc[FFN_TILE];
    #pragma unroll
    for (int j = 0; j < FFN_TILE; ++j) acc[j] = 0.0f;

    for (unsigned int v = tid; v < words_per_row; v += tcount) {
        const unsigned int g = v / words_per_group;
        const unsigned int w_ = wd[v];
        const float sv = __half2float(sd[g]), bv = __half2float(bd[g]);
        for (unsigned int j = 0; j < n; ++j) {
            const __half* a = acts + ((size_t)(base + j) * p.n_active + slot) * p.ffn_dim;
            acc[j] += q4_dot8_off(w_, a + (v << 3), sv, bv);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int j = 0; j < FFN_TILE; ++j)
            acc[j] += __shfl_down_sync(0xffffffff, acc[j], off);
    }
    __shared__ float sh[32][FFN_TILE];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < FFN_TILE; ++j) sh[warp][j] = acc[j];
    }
    __syncthreads();
    if (tid < n) {
        const unsigned int j = tid;
        float t = 0.0f;
        const unsigned int nw = (tcount + 31) >> 5;
        for (unsigned int i = 0; i < nw; ++i) t += sh[i][j];
        partials[((size_t)(base + j) * p.n_active + slot) * p.d_model + row] = t;
    }
}

extern "C" __global__ void moe_down_batch(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ acts,
    const unsigned int* __restrict__ sel,
    float* __restrict__ partials,
    OffMoe p,
    unsigned int batch)
{
    const unsigned int row0 = blockIdx.x * 2;
    const unsigned int slot = blockIdx.y;
    const unsigned int seq  = blockIdx.z;
    if (row0 >= p.d_model || slot >= p.n_active || seq >= batch) return;

    const unsigned int expert = sel[(size_t)seq * p.n_active + slot];
    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.ffn_dim >> 3;
    const unsigned int groups_per_row = p.ffn_dim / p.group_size;
    const unsigned int words_per_group = p.group_size >> 3;

    const unsigned int* wbase = reinterpret_cast<const unsigned int*>(weights + p.dw);
    const __half* sbase = reinterpret_cast<const __half*>(weights + p.ds);
    const __half* bbase = reinterpret_cast<const __half*>(weights + p.db);
    const __half* a = acts + ((size_t)seq * p.n_active + slot) * p.ffn_dim;

    __shared__ float sh[2][32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    const unsigned int nw = (tcount + 31) >> 5;

    #pragma unroll
    for (unsigned int k = 0; k < 2; ++k) {
        const unsigned int row = row0 + k;
        if (row >= p.d_model) break;
        const size_t wrow = (size_t)expert * p.d_rows + row;
        const unsigned int* wd = wbase + wrow * words_per_row;
        const __half* sd = sbase + wrow * groups_per_row;
        const __half* bd = bbase + wrow * groups_per_row;

        float acc = 0.0f;
        for (unsigned int v = tid; v < words_per_row; v += tcount) {
            const unsigned int g = v / words_per_group;
            acc += q4_dot8_off(wd[v], a + (v << 3),
                               __half2float(sd[g]), __half2float(bd[g]));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc += __shfl_down_sync(0xffffffff, acc, off);
        if (lane == 0) sh[k][warp] = acc;
    }
    __syncthreads();
    if (tid < 2) {
        const unsigned int row = row0 + tid;
        if (row < p.d_model) {
            float t = 0.0f;
            for (unsigned int i = 0; i < nw; ++i) t += sh[tid][i];
            partials[((size_t)seq * p.n_active + slot) * p.d_model + row] = t;
        }
    }
}

// Weighted sum of a sequence's expert outputs into its residual.
extern "C" __global__ void moe_reduce_batch(
    const float* __restrict__ partials,
    const float* __restrict__ wts,
    __half* __restrict__ residual,
    unsigned int d_model,
    unsigned int n_active,
    unsigned int batch)
{
    const unsigned int seq = blockIdx.y;
    if (seq >= batch) return;
    const unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= d_model) return;

    float total = 0.0f;
    for (unsigned int s = 0; s < n_active; ++s) {
        total += wts[(size_t)seq * n_active + s]
               * partials[((size_t)seq * n_active + s) * d_model + row];
    }
    const size_t o = (size_t)seq * d_model + row;
    residual[o] = __float2half(__half2float(residual[o]) + total);
}

extern "C" __global__ void embed_lookup_batch(
    const unsigned char* __restrict__ weights,
    __half* __restrict__ out,
    OffQ4 p,
    const unsigned int* __restrict__ tokens,
    unsigned int batch)
{
    const unsigned int seq = blockIdx.y;
    if (seq >= batch) return;
    const unsigned int token = tokens[seq];
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.cols) return;

    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int groups_per_row = p.cols / p.group;
    const unsigned int* w = reinterpret_cast<const unsigned int*>(weights + p.w);
    const __half* sc = reinterpret_cast<const __half*>(weights + p.s);
    const __half* bi = reinterpret_cast<const __half*>(weights + p.b);

    const unsigned int word = w[(size_t)token * words_per_row + (i >> 3)];
    const unsigned int nib = (word >> ((i & 7) * 4)) & 0xf;
    const unsigned int g = i / p.group;
    const float sv = __half2float(sc[(size_t)token * groups_per_row + g]);
    const float bv = __half2float(bi[(size_t)token * groups_per_row + g]);
    out[(size_t)seq * p.cols + i] = __float2half(nib * sv + bv);
}

// Batched lookup for a checkpoint that leaves `embed_tokens` in full
// precision -- which is every model with untied embeddings, since
// quantising a table that is only ever row-copied costs accuracy on
// each token and saves nothing at the matvec. The row is already
// __half, so this is a gather, not a dequantise.
extern "C" __global__ void embed_lookup_f16_batch(
    const unsigned char* __restrict__ weights,
    __half* __restrict__ out,
    unsigned long long w_off, unsigned int cols,
    const unsigned int* __restrict__ tokens,
    unsigned int batch)
{
    const unsigned int seq = blockIdx.y;
    if (seq >= batch) return;
    const unsigned int token = tokens[seq];
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cols) return;
    const __half* w = reinterpret_cast<const __half*>(weights + w_off);
    out[(size_t)seq * cols + i] = w[(size_t)token * cols + i];
}

// Scale the embedding by sqrt(d_model), across a batch (Gemma).
extern "C" __global__ void scale_embed_batch(
    __half* __restrict__ x, unsigned int d, float mul, unsigned int batch)
{
    const unsigned int seq = blockIdx.y;
    if (seq >= batch) return;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < d; i += gridDim.x * blockDim.x) {
        const size_t o = (size_t)seq * d + i;
        x[o] = __float2half(__half2float(x[o]) * mul);
    }
}

// RMSNorm, one block per sequence.
extern "C" __global__ void rmsnorm_batch(
    const __half* __restrict__ x,
    const unsigned char* __restrict__ weights,
    __half* __restrict__ out,
    unsigned long long w_off, unsigned int d, float eps,
    unsigned int batch, int offset_one)
{
    const unsigned int seq = blockIdx.x;
    if (seq >= batch) return;
    const __half* weight = reinterpret_cast<const __half*>(weights + w_off);
    const __half* xs = x + (size_t)seq * d;
    __half* os = out + (size_t)seq * d;
    const unsigned int tid = threadIdx.x, n = blockDim.x;

    float sum = 0.0f;
    for (unsigned int i = tid; i < d; i += n) {
        const float v = __half2float(xs[i]);
        sum = fmaf(v, v, sum);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, off);
    __shared__ float partial[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    __shared__ float scale_sh;
    if (tid == 0) {
        float t = 0.0f;
        const unsigned int nw = (n + 31) >> 5;
        for (unsigned int i = 0; i < nw; ++i) t += partial[i];
        scale_sh = rsqrtf(t / (float)d + eps);
    }
    __syncthreads();
    const float sc = scale_sh;
    for (unsigned int i = tid; i < d; i += n) {
        const float w = offset_one ? (1.0f + __half2float(weight[i]))
                                   : __half2float(weight[i]);
        os[i] = __float2half(__half2float(xs[i]) * sc * w);
    }
}

// Residual add fused with the norm of the result, per sequence.
// Per-head RMSNorm across a batch.
//
// Qwen3 norms each attention head separately: the weight is
// `head_dim` long and applies to every head, so a 4096-element q
// projection is 32 independent norms of 128. Normalising the whole
// projection with a 128-element weight reads 32x past the end of the
// weight and mixes every head's magnitude into one scale, which
// produced correct output at step 0 -- when the residual is small --
// and NaN from step 1 onwards.
//
// Grid is (head, seq); one block per head per sequence.
extern "C" __global__ void rmsnorm_heads_batch(
    const __half* __restrict__ x,
    const unsigned char* __restrict__ weights,
    __half* __restrict__ out,
    unsigned long long w_off,
    unsigned int head_dim,
    unsigned int n_heads,
    float eps,
    unsigned int batch,
    int offset_one)
{
    const unsigned int head = blockIdx.x;
    const unsigned int seq = blockIdx.y;
    if (head >= n_heads || seq >= batch) return;

    const __half* weight = reinterpret_cast<const __half*>(weights + w_off);
    const size_t base = ((size_t)seq * n_heads + head) * head_dim;
    const __half* xs = x + base;
    __half* os = out + base;
    const unsigned int tid = threadIdx.x, n = blockDim.x;

    float sum = 0.0f;
    for (unsigned int i = tid; i < head_dim; i += n) {
        const float v = __half2float(xs[i]);
        sum = fmaf(v, v, sum);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, off);
    __shared__ float partial[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    __shared__ float scale_sh;
    if (tid == 0) {
        float t = 0.0f;
        const unsigned int nw = (n + 31) >> 5;
        for (unsigned int i = 0; i < nw; ++i) t += partial[i];
        scale_sh = rsqrtf(t / (float)head_dim + eps);
    }
    __syncthreads();
    const float sc = scale_sh;
    for (unsigned int i = tid; i < head_dim; i += n) {
        const float w = offset_one ? (1.0f + __half2float(weight[i]))
                                   : __half2float(weight[i]);
        os[i] = __float2half(__half2float(xs[i]) * sc * w);
    }
}

extern "C" __global__ void accum_rmsnorm_batch(
    __half* __restrict__ residual,
    const float* __restrict__ src,
    const unsigned char* __restrict__ weights,
    __half* __restrict__ out,
    unsigned long long norm_w_off,
    float w, unsigned int d, float eps,
    unsigned int batch, int offset_one)
{
    const unsigned int seq = blockIdx.x;
    if (seq >= batch) return;
    const __half* nw = reinterpret_cast<const __half*>(weights + norm_w_off);
    __half* rs = residual + (size_t)seq * d;
    const float* ss = src + (size_t)seq * d;
    __half* os = out + (size_t)seq * d;
    const unsigned int tid = threadIdx.x, n = blockDim.x;

    float sum = 0.0f;
    for (unsigned int i = tid; i < d; i += n) {
        const float v = fmaf(w, ss[i], __half2float(rs[i]));
        rs[i] = __float2half(v);
        sum = fmaf(v, v, sum);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, off);
    __shared__ float partial[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    __shared__ float scale_sh;
    if (tid == 0) {
        float t = 0.0f;
        const unsigned int nwarp = (n + 31) >> 5;
        for (unsigned int i = 0; i < nwarp; ++i) t += partial[i];
        scale_sh = rsqrtf(t / (float)d + eps);
    }
    __syncthreads();
    const float sc = scale_sh;
    for (unsigned int i = tid; i < d; i += n) {
        const float ww = offset_one ? (1.0f + __half2float(nw[i]))
                                    : __half2float(nw[i]);
        os[i] = __float2half(__half2float(rs[i]) * sc * ww);
    }
}

extern "C" __global__ void q4_matvec_batch_h(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x,
    __half* __restrict__ out,
    OffQ4 p,
    unsigned int batch,
    unsigned int x_stride,
    unsigned int out_stride)
{
    const unsigned int row = blockIdx.x;
    const unsigned int seq = blockIdx.y;
    if (row >= p.rows || seq >= batch) return;

    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int groups_per_row = p.cols / p.group;
    const unsigned int words_per_group = p.group >> 3;

    const unsigned int* wr =
        reinterpret_cast<const unsigned int*>(weights + p.w)
        + (size_t)row * words_per_row;
    const __half* sc = reinterpret_cast<const __half*>(weights + p.s)
        + (size_t)row * groups_per_row;
    const __half* bi = reinterpret_cast<const __half*>(weights + p.b)
        + (size_t)row * groups_per_row;
    const __half* xs = x + (size_t)seq * x_stride;

    float acc = 0.0f;
    for (unsigned int v = tid; v < words_per_row; v += tcount) {
        const unsigned int g = v / words_per_group;
        acc += q4_dot8_off(wr[v], xs + (v << 3),
                           __half2float(sc[g]), __half2float(bi[g]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float ws[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const unsigned int nw = (tcount + 31) >> 5;
        float t = 0.0f;
        for (unsigned int i = 0; i < nw; ++i) t += ws[i];
        if (p.has_bias) {
            t += __half2float(
                reinterpret_cast<const __half*>(weights + p.bias)[row]);
        }
        out[(size_t)seq * out_stride + row] = __float2half(t);
    }
}

// One weight row against SEVERAL sequences in a single pass.
//
// `q4_matvec_batch_h` gives each (row, seq) its own block, so a weight
// row is read and dequantised once per sequence. Decode does not care
// -- it has one position per sequence and is bound by reading the
// weights at all -- but prefill pushes many positions of the SAME
// sequence through one pass, and there the row is re-read for every
// one of them.
//
// Here the row is read once and dequantised once, and the eight
// dequantised values are reused across every sequence in the pass.
// The weight traffic falls by the pass width; the activation traffic
// rises, which is the right trade because the weights are 4-bit rows
// of thousands of columns and the activations are a handful of f16
// vectors.
//
// MAXN caps how many sequences one block accumulates in registers.
// Wider passes loop over tiles of MAXN, so correctness never depends
// on the batch fitting.
#ifndef GEMM_MAXN
#define GEMM_MAXN 16
#endif

// act(gate) * up, elementwise, and the f32 partial the reduce wants.
//
// When cuBLAS computes gate and up, the fused activation inside
// moe_gate_up_tile has nowhere to live, so it becomes this. Two reads
// and one write per element -- negligible against three GEMMs.
extern "C" __global__ void ffn_act_mul(
    const __half* __restrict__ gate,
    const __half* __restrict__ up,
    __half* __restrict__ out,
    unsigned int n,
    int gelu)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __half2float(gate[i]);
    out[i] = __float2half(ffn_act(v, gelu) * __half2float(up[i]));
}

// Widen cuBLAS's f16 result to the f32 partial buffer the reduce reads.
extern "C" __global__ void widen_f16_f32(
    const __half* __restrict__ src, float* __restrict__ dst, unsigned int n)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

// Unpack a whole quantised matrix into f16, once.
//
// The engine's own kernels dequantise a weight once per SEQUENCE. At
// batch 32 that is the same word unpacked 32 times, and it is why
// throughput was flat in the batch dimension. Unpacking once per layer
// per step into a scratch buffer and handing that to cuBLAS measured
// 8.78x at batch 32 and 17.37x at batch 64.
//
// ONE THREAD PER PACKED WORD, not per weight. Per weight, eight threads
// hit the same word, each re-read the scale and bias, and each wrote
// two bytes: 356 GB/s of this A100's 1935. Per word, each of those is
// read once and the eight halves leave as a single 16-byte store:
// 1419 GB/s, 4x faster, 73% of the hardware.
//
// Four words per thread was SLOWER than one (711 GB/s) -- it recomputed
// the row and group indices four times and the uint4 would not stay in
// registers. More work per thread is not automatically better.
extern "C" __global__ void q4_dequantise(
    const unsigned char* __restrict__ weights,
    __half* __restrict__ out,
    OffQ4 p)
{
    const size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int wpr = p.cols >> 3;
    if (v >= (size_t)p.rows * wpr) return;

    const unsigned int row = v / wpr, wi = v % wpr;
    const unsigned int word =
        reinterpret_cast<const unsigned int*>(weights + p.w)[v];
    const size_t g = (size_t)row * (p.cols / p.group) + (wi * 8) / p.group;
    const float s = __half2float(
        reinterpret_cast<const __half*>(weights + p.s)[g]);
    const float b = __half2float(
        reinterpret_cast<const __half*>(weights + p.b)[g]);

    __half2 o[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float a = (float)((word >> (8 * k))     & 0xF) * s + b;
        const float c = (float)((word >> (8 * k + 4)) & 0xF) * s + b;
        o[k] = __floats2half2_rn(a, c);
    }
    *reinterpret_cast<float4*>(out + v * 8) = *reinterpret_cast<float4*>(o);
}

// int4 GEMM on TENSOR CORES.
//
// The CUDA cores this engine uses peak at 19.5 TFLOPS on an A100. The
// tensor cores on the same chip run mma.sync at a measured 261. At
// batch 32 a Mistral-7B FFN matmul reads 29.4 MB of int4 weights, so at
// the measured 1935 GB/s bandwidth allows 248 TFLOPS -- compute and
// memory meet at ~250 and neither idles. That balance is why int4 and
// tensor cores belong together: the same matmul in fp16 caps at 62.
//
// THE TILE SHAPE IS THE WHOLE DESIGN. A first version dequantised a
// 16x16 weight tile every k-step and measured 3.52 TFLOPS -- barely
// above the 2.26 of the FMA kernel it replaced, and far below the
// 12.29 a plain fp16 WMMA kernel reaches on the same shape. The matmul
// was never the bottleneck: unpacking 256 nibbles through shared memory
// to feed 4096 FLOP of tensor-core work leaves the tensor core idle
// most of the time, and each dequantised weight was reused only 16
// times.
//
// So the tile is wide enough in N to cover the whole batch at once, and
// deep enough in K that one dequantise feeds several mma.sync calls.
// That is what "reuse across the batch" actually means, and it is the
// property Marlin is built around.
#include <mma.h>
#define WM 16                 // rows of weights per warp tile
#define WN 16                 // batch columns per tile
#define WK 16                 // k per mma.sync
#define WKTILE 64             // k dequantised at once: 4 mma.sync per unpack
#define WMMA_WARPS 4

extern "C" __global__ void q4_gemm_wmma(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x,
    __half* __restrict__ out,
    OffQ4 p,
    unsigned int batch,
    unsigned int x_stride,
    unsigned int out_stride)
{
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    const unsigned int warp = threadIdx.x / 32;
    const unsigned int lane = threadIdx.x % 32;
    const unsigned int row0 = (blockIdx.x * WMMA_WARPS + warp) * WM;
    if (row0 >= p.rows) return;

    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int groups_per_row = p.cols / p.group;
    const unsigned int words_per_group = p.group >> 3;

    const unsigned int* wr =
        reinterpret_cast<const unsigned int*>(weights + p.w);
    const __half* scb = reinterpret_cast<const __half*>(weights + p.s);
    const __half* bib = reinterpret_cast<const __half*>(weights + p.b);

    // One WKTILE-deep slab of dequantised weights per warp, reused by
    // every mma.sync over that slab and by every batch tile.
    __shared__ __half Wt[WMMA_WARPS][WM * WKTILE];
    __shared__ __half Xt[WMMA_WARPS][WN * WKTILE];

    // The batch is covered in ceil(batch/WN) tiles; each keeps its own
    // accumulator so the k loop runs once for all of them.
    const unsigned int ntile = (batch + WN - 1) / WN;
    wmma::fragment<wmma::accumulator, WM, WN, WK, float> acc[2];
    for (unsigned int t = 0; t < 2; ++t) wmma::fill_fragment(acc[t], 0.0f);

    for (unsigned int k0 = 0; k0 < p.cols; k0 += WKTILE) {
        // --- dequantise WM x WKTILE once ---
        for (unsigned int i = lane; i < WM * WKTILE; i += 32) {
            const unsigned int r = i / WKTILE, kk = i % WKTILE;
            const unsigned int row = row0 + r, kidx = k0 + kk;
            __half v = __float2half(0.0f);
            if (row < p.rows && kidx < p.cols) {
                const unsigned int word = wr[(size_t)row * words_per_row + (kidx >> 3)];
                const unsigned int nib = (word >> (4 * (kidx & 7))) & 0xF;
                const unsigned int g = (kidx >> 3) / words_per_group;
                const size_t gi = (size_t)row * groups_per_row + g;
                v = __float2half((float)nib * __half2float(scb[gi])
                                 + __half2float(bib[gi]));
            }
            Wt[warp][i] = v;
        }

        for (unsigned int t = 0; t < ntile && t < 2; ++t) {
            // --- stage this batch tile's activations, col_major ---
            for (unsigned int i = lane; i < WN * WKTILE; i += 32) {
                const unsigned int j = i / WKTILE, kk = i % WKTILE;
                const unsigned int col = t * WN + j, kidx = k0 + kk;
                __half v = __float2half(0.0f);
                if (col < batch && kidx < p.cols)
                    v = x[(size_t)col * x_stride + kidx];
                Xt[warp][j * WKTILE + kk] = v;
            }
            __syncwarp();
            // --- several mma.sync over the SAME dequantised slab ---
            for (unsigned int kk = 0; kk < WKTILE; kk += WK) {
                wmma::fragment<wmma::matrix_a, WM, WN, WK, __half, wmma::row_major> fw;
                wmma::fragment<wmma::matrix_b, WM, WN, WK, __half, wmma::col_major> fx;
                wmma::load_matrix_sync(fw, Wt[warp] + kk, WKTILE);
                wmma::load_matrix_sync(fx, Xt[warp] + kk, WKTILE);
                wmma::mma_sync(acc[t], fw, fx, acc[t]);
            }
            __syncwarp();
        }
    }

    __shared__ float Ct[WMMA_WARPS][WM * WN];
    for (unsigned int t = 0; t < ntile && t < 2; ++t) {
        wmma::store_matrix_sync(Ct[warp], acc[t], WN, wmma::mem_row_major);
        __syncwarp();
        for (unsigned int i = lane; i < WM * WN; i += 32) {
            const unsigned int r = i / WN, j = i % WN;
            const unsigned int row = row0 + r, col = t * WN + j;
            if (row >= p.rows || col >= batch) continue;
            float v = Ct[warp][i];
            if (p.has_bias)
                v += __half2float(reinterpret_cast<const __half*>(weights + p.bias)[row]);
            out[(size_t)col * out_stride + row] = __float2half(v);
        }
        __syncwarp();
    }
#else
    // Tensor cores need sm_80. Older targets get an empty kernel; the
    // host selects this only where they exist.
    (void)weights; (void)x; (void)out; (void)p;
    (void)batch; (void)x_stride; (void)out_stride;
#endif
}

extern "C" __global__ void q4_gemm_batch_h(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x,
    __half* __restrict__ out,
    OffQ4 p,
    unsigned int batch,
    unsigned int x_stride,
    unsigned int out_stride)
{
    const unsigned int row = blockIdx.x;
    const unsigned int tile = blockIdx.y * GEMM_MAXN;
    if (row >= p.rows || tile >= batch) return;
    const unsigned int n = min(GEMM_MAXN, batch - tile);

    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int groups_per_row = p.cols / p.group;
    const unsigned int words_per_group = p.group >> 3;

    const unsigned int* wr =
        reinterpret_cast<const unsigned int*>(weights + p.w)
        + (size_t)row * words_per_row;
    const __half* sc = reinterpret_cast<const __half*>(weights + p.s)
        + (size_t)row * groups_per_row;
    const __half* bi = reinterpret_cast<const __half*>(weights + p.b)
        + (size_t)row * groups_per_row;

    float acc[GEMM_MAXN];
    #pragma unroll
    for (unsigned int j = 0; j < GEMM_MAXN; ++j) acc[j] = 0.0f;

    for (unsigned int v = tid; v < words_per_row; v += tcount) {
        const unsigned int g = v / words_per_group;
        const float s_v = __half2float(sc[g]);
        const float b_v = __half2float(bi[g]);
        // Dequantise the eight nibbles ONCE for this word.
        const unsigned int w = wr[v];
        float d[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            d[k] = (float)((w >> (4 * k)) & 0xf) * s_v + b_v;

        const unsigned int base = v << 3;
        for (unsigned int j = 0; j < n; ++j) {
            const __half* xs = x + (size_t)(tile + j) * x_stride + base;
            float t = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                t = fmaf(d[k], __half2float(xs[k]), t);
            acc[j] += t;
        }
    }

    __shared__ float ws[32][GEMM_MAXN];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    for (unsigned int j = 0; j < n; ++j) {
        float a = acc[j];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            a += __shfl_down_sync(0xffffffff, a, off);
        if (lane == 0) ws[warp][j] = a;
    }
    __syncthreads();
    if (tid < n) {
        const unsigned int nw = (tcount + 31) >> 5;
        float t = 0.0f;
        for (unsigned int i = 0; i < nw; ++i) t += ws[i][tid];
        if (p.has_bias) {
            t += __half2float(
                reinterpret_cast<const __half*>(weights + p.bias)[row]);
        }
        out[(size_t)(tile + tid) * out_stride + row] = __float2half(t);
    }
}

extern "C" __global__ void q4_matvec_off_h(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x,
    __half* __restrict__ out,
    OffQ4 p)
{
    const unsigned int row = blockIdx.x;
    if (row >= p.rows) return;

    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int groups_per_row = p.cols / p.group;
    const unsigned int words_per_group = p.group >> 3;

    const unsigned int* wr =
        reinterpret_cast<const unsigned int*>(weights + p.w)
        + (size_t)row * words_per_row;
    const __half* sc = reinterpret_cast<const __half*>(weights + p.s)
                     + (size_t)row * groups_per_row;
    const __half* bi = reinterpret_cast<const __half*>(weights + p.b)
                     + (size_t)row * groups_per_row;

    float acc = 0.0f;
    for (unsigned int v = tid; v < words_per_row; v += tcount) {
        const unsigned int word = wr[v];
        const unsigned int g = v / words_per_group;
        const __half* xp = x + (v << 3);
        acc += q4_dot8_off(word, xp, __half2float(sc[g]), __half2float(bi[g]));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float warp_sums[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) warp_sums[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const unsigned int nw = (tcount + 31) >> 5;
        float t = 0.0f;
        for (unsigned int i = 0; i < nw; ++i) t += warp_sums[i];
        // Qwen2's learned q/k/v bias. Added in float before the cast,
        // so it is not rounded twice.
        if (p.has_bias) {
            t += __half2float(
                reinterpret_cast<const __half*>(weights + p.bias)[row]);
        }
        out[row] = __float2half(t);
    }
}

// RMSNorm over several independent vectors in one launch.
//
// A Qwen3 token runs 193 rmsnorm launches, each a single block over 2048
// elements: 11.3 us apiece, 2.17 ms per token, for a kernel that moves
// 4 KB. Most of that is launch overhead.
//
// One block per vector lets the per-layer norms that do not depend on each
// other go in one launch. `offsets` names where each weight lives, so the
// caller batches whatever is independent.
//
// NOT CURRENTLY LAUNCHED: the batched path uses `rmsnorm_batch`, which
// norms one vector per sequence. This form batches INDEPENDENT norms
// instead, which the current layer order has none of -- every norm
// feeds the next operation. It stays for the measurement above, which
// is the reason the per-layer norms were batched at all.
extern "C" __global__ void rmsnorm_batch_off(
    const __half* __restrict__ x,          // [n][d]
    const unsigned char* __restrict__ weights,
    __half* __restrict__ out,              // [n][d]
    const unsigned long long* __restrict__ offsets,  // [n]
    unsigned int d, float eps)
{
    const unsigned int vec = blockIdx.x;
    const __half* xv = x + (size_t)vec * d;
    __half* ov = out + (size_t)vec * d;
    const __half* weight =
        reinterpret_cast<const __half*>(weights + offsets[vec]);

    const unsigned int tid = threadIdx.x, n = blockDim.x;
    float sum = 0.0f;
    for (unsigned int i = tid; i < d; i += n) {
        const float v = __half2float(xv[i]);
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

    const float sc = scale_sh;
    for (unsigned int i = tid; i < d; i += n) {
        ov[i] = __float2half(__half2float(xv[i]) * sc * __half2float(weight[i]));
    }
}


// Per-head RMSNorm over two independent tensors in one launch.
//
// q_norm and k_norm both read projections of the same norm1(x) and
// neither feeds the other, so they are the only genuinely independent
// pair among the 193 RMSNorm calls in a Qwen3 token. norm1 and norm2 sit
// on opposite sides of the attention block and its residual add, so they
// cannot join.
//
// Each block still computes its OWN sum of squares over its OWN head.
// Nothing is shared across heads or across the q/k boundary -- a
// whole-projection normalisation applied per head was already a
// correctness bug here once.
//
// Blocks [0, n_heads) handle q; blocks [n_heads, n_heads + n_kv_heads)
// handle k.
extern "C" __global__ void rmsnorm_qk_off(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const unsigned char* __restrict__ weights,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    unsigned long long q_w_off,
    unsigned long long k_w_off,
    unsigned int n_heads,
    unsigned int n_kv_heads,
    unsigned int head_dim,
    float eps)
{
    const unsigned int blk = blockIdx.x;
    const bool is_q = blk < n_heads;
    const unsigned int head = is_q ? blk : (blk - n_heads);
    if (!is_q && head >= n_kv_heads) return;

    const __half* src = is_q ? q : k;
    __half* dst = is_q ? q_out : k_out;
    const __half* weight = reinterpret_cast<const __half*>(
        weights + (is_q ? q_w_off : k_w_off));

    const __half* xh = src + (size_t)head * head_dim;
    __half* oh = dst + (size_t)head * head_dim;

    const unsigned int tid = threadIdx.x, n = blockDim.x;
    float sum = 0.0f;
    for (unsigned int i = tid; i < head_dim; i += n) {
        const float v = __half2float(xh[i]);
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
        scale_sh = rsqrtf(t / (float)head_dim + eps);
    }
    __syncthreads();

    const float sc = scale_sh;
    for (unsigned int i = tid; i < head_dim; i += n) {
        oh[i] = __float2half(__half2float(xh[i]) * sc * __half2float(weight[i]));
    }
}

// Whole-projection variant of the same idea, for families whose q/k norm
// weight spans the full projection rather than one head. Two blocks.
extern "C" __global__ void rmsnorm_qk_whole_off(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const unsigned char* __restrict__ weights,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    unsigned long long q_w_off,
    unsigned long long k_w_off,
    unsigned int qdim,
    unsigned int kvdim,
    float eps)
{
    const bool is_q = blockIdx.x == 0;
    const unsigned int d = is_q ? qdim : kvdim;
    const __half* xh = is_q ? q : k;
    __half* oh = is_q ? q_out : k_out;
    const __half* weight = reinterpret_cast<const __half*>(
        weights + (is_q ? q_w_off : k_w_off));

    const unsigned int tid = threadIdx.x, n = blockDim.x;
    float sum = 0.0f;
    for (unsigned int i = tid; i < d; i += n) {
        const float v = __half2float(xh[i]);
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

    const float sc = scale_sh;
    for (unsigned int i = tid; i < d; i += n) {
        oh[i] = __float2half(__half2float(xh[i]) * sc * __half2float(weight[i]));
    }
}


// Barrier-free attention: one WARP per (head, chunk).
//
// The 128-thread version needs two __syncthreads() per sequence position:
// four warps cannot combine a dot product without one, and a second is
// needed before the next iteration overwrites the shared slot. At context
// 4096 that is 1024 serialised barriers per block, and bandwidth
// saturates at 19 GB/s -- 1.2% of roofline -- regardless of context. The
// kernel was barrier-bound, not memory- or latency-bound.
//
// With 32 threads the whole reduction is __shfl within one warp, which
// needs no barrier and no shared memory. Each thread then owns head_dim/32
// = 4 output dimensions instead of one, held in registers.
//
// More blocks compensate for the narrower ones: the launcher raises the
// chunk count so the grid still fills 108 SMs.
// Registers per thread for the output accumulator.
//
// With 32 threads a head of `head_dim` gives each thread
// head_dim/32 dimensions: 2 for head_dim 64, 4 for 128, 8 for 256.
// This is the array bound, so it must cover the LARGEST head the
// engine will see -- the loops below run to the runtime `dpt`, so a
// smaller head simply uses fewer of them.
//
// It was 4, which silently dropped the upper half of every head on
// Gemma 2 (head_dim 256): the kernel read and wrote only dimensions
// 0..127 and attention came out of a half-sized head. Qwen, OLMoE and
// TinyLlama are 64 or 128 and were unaffected, which is why Gemma
// alone produced degenerate text.
#define ATTN_DIMS_PER_THREAD 8

// Paged attention across a batch.
//
// Each sequence indexes its own row of the block table and its own
// length, which is what the whole page scheduler exists to make
// possible: sequences admitted at different times are at different
// positions, and their KV need not be contiguous.
//
// Grid is (head, chunk, seq). The KV pages are shared storage, so a
// sequence reads only the pages its own table names.
extern "C" __global__ void paged_attention_batch(
    const __half* __restrict__ q,
    const __half* __restrict__ k_pages,
    const __half* __restrict__ v_pages,
    const unsigned int* __restrict__ block_tables,
    float* __restrict__ part_acc,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    AttnFastParams p,
    unsigned int n_chunks,
    const unsigned int* __restrict__ lengths,
    unsigned int batch,
    unsigned int table_stride)
{
    const unsigned int head  = blockIdx.x;
    const unsigned int chunk = blockIdx.y;
    const unsigned int seq   = blockIdx.z;
    if (head >= p.n_heads || chunk >= n_chunks || seq >= batch) return;

    const unsigned int lane = threadIdx.x;
    const unsigned int hd = p.head_dim;
    const unsigned int dpt = hd >> 5;
    // A head wider than the accumulator would be truncated in
    // silence, which is how Gemma 2 ran at full speed on half of
    // every head. Write zeros instead: wrong output that is obviously
    // wrong beats wrong output that reads as a bad model.
    if (dpt > ATTN_DIMS_PER_THREAD) return;

    const unsigned int len = lengths[seq];
    const unsigned int first =
        (p.window != 0 && len > p.window) ? (len - p.window) : 0u;
    const unsigned int span = len - first;
    const unsigned int per_chunk = (span + n_chunks - 1) / n_chunks;
    const unsigned int start = first + chunk * per_chunk;
    const unsigned int end = min(start + per_chunk, len);

    const size_t pbase =
        (((size_t)seq * p.n_heads + head) * n_chunks + chunk);
    const size_t out_base = pbase * hd;

    if (start >= end) {
        for (unsigned int i = 0; i < dpt; ++i)
            part_acc[out_base + lane * dpt + i] = 0.0f;
        if (lane == 0) {
            part_m[pbase] = -INFINITY;
            part_l[pbase] = 0.0f;
        }
        return;
    }

    const unsigned int group = p.n_heads / p.n_kv_heads;
    const unsigned int kv_head = head / group;
    const unsigned int* table = block_tables + (size_t)seq * table_stride;
    const __half* qs = q + (size_t)seq * p.n_heads * hd;

    float qd[ATTN_DIMS_PER_THREAD];
    float acc[ATTN_DIMS_PER_THREAD];
    #pragma unroll
    for (unsigned int i = 0; i < dpt; ++i) {
        const unsigned int dd = lane * dpt + i;
        qd[i] = (dd < hd) ? __half2float(qs[(size_t)head * hd + dd]) : 0.0f;
        acc[i] = 0.0f;
    }

    float m_i = -INFINITY, l_i = 0.0f;
    for (unsigned int pos = start; pos < end; ++pos) {
        const unsigned int page = table[pos / p.page_size];
        const unsigned int slot = pos % p.page_size;
        const size_t base =
            (((size_t)page * p.page_size + slot) * p.n_kv_heads + kv_head) * hd;

        float prod = 0.0f;
        #pragma unroll
        for (unsigned int i = 0; i < dpt; ++i) {
            const unsigned int dd = lane * dpt + i;
            if (dd < hd) prod = fmaf(qd[i], __half2float(k_pages[base + dd]), prod);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            prod += __shfl_xor_sync(0xffffffff, prod, off);

        float dot = prod * p.scale;
        if (p.softcap != 0.0f) dot = p.softcap * tanhf(dot / p.softcap);

        const float m_new = fmaxf(m_i, dot);
        const float corr = __expf(m_i - m_new);
        const float w = __expf(dot - m_new);
        #pragma unroll
        for (unsigned int i = 0; i < dpt; ++i) {
            const unsigned int dd = lane * dpt + i;
            const float vv = (dd < hd) ? __half2float(v_pages[base + dd]) : 0.0f;
            acc[i] = fmaf(acc[i], corr, w * vv);
        }
        l_i = fmaf(l_i, corr, w);
        m_i = m_new;
    }

    #pragma unroll
    for (unsigned int i = 0; i < dpt; ++i) {
        const unsigned int dd = lane * dpt + i;
        if (dd < hd) part_acc[out_base + dd] = acc[i];
    }
    if (lane == 0) {
        part_m[pbase] = m_i;
        part_l[pbase] = l_i;
    }
}

// Merge the per-chunk partials, per sequence.
extern "C" __global__ void attention_merge_batch(
    const float* __restrict__ part_acc,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    __half* __restrict__ out,
    AttnFastParams p,
    unsigned int n_chunks,
    unsigned int batch)
{
    const unsigned int head = blockIdx.x;
    const unsigned int seq  = blockIdx.y;
    const unsigned int d = threadIdx.x;
    if (head >= p.n_heads || seq >= batch || d >= p.head_dim) return;
    const unsigned int hd = p.head_dim;

    float m_f = -INFINITY, l_f = 0.0f, acc = 0.0f;
    for (unsigned int c = 0; c < n_chunks; ++c) {
        const size_t pb = ((size_t)seq * p.n_heads + head) * n_chunks + c;
        const float m_c = part_m[pb];
        if (m_c == -INFINITY) continue;
        const float l_c = part_l[pb];
        const float v = part_acc[pb * hd + d];
        const float m_new = fmaxf(m_f, m_c);
        const float c_f = (m_f == -INFINITY) ? 0.0f : __expf(m_f - m_new);
        const float c_c = __expf(m_c - m_new);
        acc = fmaf(acc, c_f, v * c_c);
        l_f = fmaf(l_f, c_f, l_c * c_c);
        m_f = m_new;
    }
    const float inv = (l_f > 0.0f) ? (1.0f / l_f) : 0.0f;
    out[((size_t)seq * p.n_heads + head) * hd + d] = __float2half(acc * inv);
}


extern "C" __global__ void paged_attention_warp(
    const __half* __restrict__ q,
    const __half* __restrict__ k_pages,
    const __half* __restrict__ v_pages,
    const unsigned int* __restrict__ block_table,
    float* __restrict__ part_acc,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    AttnFastParams p,
    unsigned int n_chunks,
    const unsigned int* __restrict__ seq_len_ptr)
{
    const unsigned int head  = blockIdx.x;
    const unsigned int chunk = blockIdx.y;
    if (head >= p.n_heads || chunk >= n_chunks) return;

    const unsigned int lane = threadIdx.x;      // 0..31, one warp
    const unsigned int hd = p.head_dim;
    const unsigned int dpt = hd >> 5;           // dims per thread
    // A head wider than the accumulator would be truncated in
    // silence, which is how Gemma 2 ran at full speed on half of
    // every head. Write zeros instead: wrong output that is obviously
    // wrong beats wrong output that reads as a bad model.
    if (dpt > ATTN_DIMS_PER_THREAD) return;

    const unsigned int len = seq_len_ptr[0];
    // A windowed layer attends only the last `window` tokens. Gemma 2
    // alternates windowed and full layers 1:1; Gemma 3 runs five
    // windowed then one full. `window == 0` means full attention, which
    // is every layer of every other model.
    const unsigned int first =
        (p.window != 0 && len > p.window) ? (len - p.window) : 0u;
    const unsigned int span = len - first;
    const unsigned int per_chunk = (span + n_chunks - 1) / n_chunks;
    const unsigned int start = first + chunk * per_chunk;
    const unsigned int end = min(start + per_chunk, len);
    const size_t out_base = ((size_t)head * n_chunks + chunk) * hd;

    if (start >= end) {
        for (unsigned int i = 0; i < dpt; ++i)
            part_acc[out_base + lane * dpt + i] = 0.0f;
        if (lane == 0) {
            part_m[head * n_chunks + chunk] = -INFINITY;
            part_l[head * n_chunks + chunk] = 0.0f;
        }
        return;
    }

    const unsigned int group = p.n_heads / p.n_kv_heads;
    const unsigned int kv_head = head / group;

    // Each thread holds its dims' query values and accumulators.
    float qd[ATTN_DIMS_PER_THREAD];
    float acc[ATTN_DIMS_PER_THREAD];
    #pragma unroll
    for (unsigned int i = 0; i < dpt; ++i) {
        const unsigned int d = lane * dpt + i;
        qd[i] = (d < hd) ? __half2float(q[(size_t)head * hd + d]) : 0.0f;
        acc[i] = 0.0f;
    }

    float m_i = -INFINITY, l_i = 0.0f;

    for (unsigned int pos = start; pos < end; ++pos) {
        const unsigned int page = block_table[pos / p.page_size];
        const unsigned int slot = pos % p.page_size;
        const size_t base =
            (((size_t)page * p.page_size + slot) * p.n_kv_heads + kv_head) * hd;

        float prod = 0.0f;
        #pragma unroll
        for (unsigned int i = 0; i < dpt; ++i) {
            const unsigned int d = lane * dpt + i;
            if (d < hd) prod = fmaf(qd[i], __half2float(k_pages[base + d]), prod);
        }
        // Whole reduction inside one warp: no barrier, no shared memory.
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            prod += __shfl_xor_sync(0xffffffff, prod, off);
        float dot = prod * p.scale;
        if (p.softcap != 0.0f) dot = p.softcap * tanhf(dot / p.softcap);

        const float m_new = fmaxf(m_i, dot);
        const float corr = __expf(m_i - m_new);
        const float w = __expf(dot - m_new);
        #pragma unroll
        for (unsigned int i = 0; i < dpt; ++i) {
            const unsigned int d = lane * dpt + i;
            if (d < hd)
                acc[i] = fmaf(acc[i], corr, w * __half2float(v_pages[base + d]));
        }
        l_i = fmaf(l_i, corr, w);
        m_i = m_new;
    }

    #pragma unroll
    for (unsigned int i = 0; i < dpt; ++i) {
        const unsigned int d = lane * dpt + i;
        if (d < hd) part_acc[out_base + d] = acc[i];
    }
    if (lane == 0) {
        part_m[head * n_chunks + chunk] = m_i;
        part_l[head * n_chunks + chunk] = l_i;
    }
}


// TRIED AND REVERTED: hoisting the activation sum out of the matvec.
//
// The quantised dot expands as
//     sum((nibble*scale + bias) * x) = scale*sum(nibble*x) + bias*sum(x)
// and the second term depends only on the activations. Every row was
// recomputing it -- 4096 rows x 2048 columns is 8.4M redundant adds per
// projection -- and SASS confirmed FADD as the largest instruction class
// in the loop, 47 of 256.
//
// Hoisting it cut FADD from 47 to 38 but raised total instructions from
// 264 to 464, because the bias contribution then needs one multiply-add
// per group at the end, executed by thread 0 while the other 127 wait.
//
// Measured on the real shapes at production geometry:
//
//   4096x2048   17.41 us -> 18.43 us   0.94x
//   2048x4096   17.41 us -> 19.46 us   0.89x
//   plus 8.19 us per layer for the group sums themselves
//
// Numerically correct (max relative difference 3e-5) but slower. The
// inner-loop FADDs run in parallel across 128 threads; the per-group
// epilogue does not. Instruction count is not cost when the instructions
// removed were parallel and the ones added are serial.


// Residual add fused with the RMSNorm that consumes it.
//
// A Qwen3 token runs 95 of these pairs: 48 where the attention output is
// added to the residual and then normed for the router, and 47 where the
// MoE output is added and normed for the next layer's projections. Each
// pair is two launches over the same 4 KB vector, and the second has to
// re-read what the first just wrote.
//
// The 145 serially dependent norms cannot be BATCHED for exactly the
// reason they can be FUSED: each depends on the value its predecessor
// produced, so producer and consumer belong in one kernel.
//
// The updated residual is written out as well as normed, because later
// layers read it. Dropping that would be a correctness bug, not an
// optimisation.
extern "C" __global__ void accum_rmsnorm(
    __half* __restrict__ residual,          // in: x, out: x + w*src
    const float* __restrict__ src,
    const unsigned char* __restrict__ weights,
    __half* __restrict__ out,               // normed result
    unsigned long long norm_w_off,
    float w,
    unsigned int d,
    float eps)
{
    const __half* nw = reinterpret_cast<const __half*>(weights + norm_w_off);
    const unsigned int tid = threadIdx.x, n = blockDim.x;

    // Add and accumulate the sum of squares in one pass, keeping the
    // updated value in a register so the norm does not re-read it.
    float sum = 0.0f;
    for (unsigned int i = tid; i < d; i += n) {
        const float v = fmaf(w, src[i], __half2float(residual[i]));
        residual[i] = __float2half(v);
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
        const unsigned int nw_ = (n + 31) >> 5;
        for (unsigned int i = 0; i < nw_; ++i) t += partial[i];
        scale_sh = rsqrtf(t / (float)d + eps);
    }
    __syncthreads();

    const float sc = scale_sh;
    for (unsigned int i = tid; i < d; i += n) {
        out[i] = __float2half(__half2float(residual[i]) * sc * __half2float(nw[i]));
    }
}

// Same, for the MoE reduce whose per-slot weights come from the router.
// Gemma 2/3 sandwich norms: normalise a sublayer's OUTPUT, then add it
// to the residual -- the reverse of everywhere else.
//
// Llama and Gemma 1 do `residual += out; next = norm(residual)`, which
// `accum_rmsnorm` fuses. Gemma 2/3 do `residual += norm(out)`, so the
// norm runs over the sublayer output rather than the sum, and the
// residual is left unnormalised for the next sublayer to read.
//
// The same `post_attention_layernorm` tensor drives both, which is why
// the artifact carries a flag: the names cannot tell them apart, and
// reading one as the other produces fluent nonsense.
// Gemma 2 caps the final logits: x/c -> tanh -> x*c.
//
// The cap is strictly monotone, so it cannot reorder logits and greedy
// decoding is unaffected -- verified across the real cap of 30.0. It
// changes the distribution a sampler sees, though, so it is applied
// rather than skipped: a temperature or top-p sampler added later would
// otherwise read uncapped logits and draw from the wrong distribution.
extern "C" __global__ void softcap_logits(
    float* __restrict__ logits, unsigned int n, float cap)
{
    if (cap == 0.0f) return;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += gridDim.x * blockDim.x) {
        logits[i] = cap * tanhf(logits[i] / cap);
    }
}

extern "C" __global__ void norm_then_accum(
    __half* __restrict__ residual,
    const float* __restrict__ src,
    const unsigned char* __restrict__ weights,
    unsigned long long w_off,
    unsigned int d,
    float eps,
    int offset_one)
{
    const __half* weight = reinterpret_cast<const __half*>(weights + w_off);
    const unsigned int tid = threadIdx.x, n = blockDim.x;

    float sum = 0.0f;
    for (unsigned int i = tid; i < d; i += n) {
        const float v = src[i];
        sum = fmaf(v, v, sum);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, off);
    __shared__ float partial[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    __shared__ float scale_sh;
    if (tid == 0) {
        float t = 0.0f;
        const unsigned int nw = (n + 31) >> 5;
        for (unsigned int i = 0; i < nw; ++i) t += partial[i];
        scale_sh = rsqrtf(t / (float)d + eps);
    }
    __syncthreads();
    const float sc = scale_sh;

    for (unsigned int i = tid; i < d; i += n) {
        const float w = offset_one ? (1.0f + __half2float(weight[i]))
                                   : __half2float(weight[i]);
        residual[i] = __float2half(
            __half2float(residual[i]) + src[i] * sc * w);
    }
}

// `norm_then_accum` across a batch: one block per sequence.
//
// Gemma's sandwich norms normalise a sub-layer's OUTPUT and add that
// into the residual, rather than normalising the input on the way in.
// Both of its uses -- after attention and after the FFN -- have this
// shape, so one batched kernel serves both.
extern "C" __global__ void norm_then_accum_batch(
    __half* __restrict__ residual,
    const float* __restrict__ src,
    const unsigned char* __restrict__ weights,
    unsigned long long w_off,
    unsigned int d,
    float eps,
    int offset_one,
    unsigned int batch)
{
    const unsigned int seq = blockIdx.x;
    if (seq >= batch) return;
    const __half* weight = reinterpret_cast<const __half*>(weights + w_off);
    __half* res = residual + (size_t)seq * d;
    const float* in = src + (size_t)seq * d;
    const unsigned int tid = threadIdx.x, n = blockDim.x;

    float sum = 0.0f;
    for (unsigned int i = tid; i < d; i += n) {
        const float v = in[i];
        sum = fmaf(v, v, sum);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, off);
    __shared__ float partial[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    __shared__ float scale_sh;
    if (tid == 0) {
        float t = 0.0f;
        const unsigned int nw = (n + 31) >> 5;
        for (unsigned int i = 0; i < nw; ++i) t += partial[i];
        scale_sh = rsqrtf(t / (float)d + eps);
    }
    __syncthreads();
    const float sc = scale_sh;

    for (unsigned int i = tid; i < d; i += n) {
        const float w = offset_one ? (1.0f + __half2float(weight[i]))
                                   : __half2float(weight[i]);
        res[i] = __float2half(__half2float(res[i]) + in[i] * sc * w);
    }
}

extern "C" __global__ void moe_reduce_rmsnorm(
    __half* __restrict__ residual,
    const float* __restrict__ partials,
    const float* __restrict__ wts,
    const unsigned char* __restrict__ weights,
    __half* __restrict__ out,
    unsigned long long norm_w_off,
    unsigned int d,
    unsigned int n_active,
    float eps)
{
    const __half* nw = reinterpret_cast<const __half*>(weights + norm_w_off);
    const unsigned int tid = threadIdx.x, n = blockDim.x;

    float sum = 0.0f;
    for (unsigned int i = tid; i < d; i += n) {
        float total = 0.0f;
        for (unsigned int s = 0; s < n_active; ++s) {
            total = fmaf(wts[s], partials[(size_t)s * d + i], total);
        }
        const float v = __half2float(residual[i]) + total;
        residual[i] = __float2half(v);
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
        const unsigned int nw_ = (n + 31) >> 5;
        for (unsigned int i = 0; i < nw_; ++i) t += partial[i];
        scale_sh = rsqrtf(t / (float)d + eps);
    }
    __syncthreads();

    const float sc = scale_sh;
    for (unsigned int i = tid; i < d; i += n) {
        out[i] = __float2half(__half2float(residual[i]) * sc * __half2float(nw[i]));
    }
}

// Map the router's expert ids to cache slots, on the device.
//
// The streaming path's dominant cost is not bandwidth but a host round
// trip: the host must learn which experts a layer selected before it can
// copy them, and reading `sel` back is a full sync. Measured at 8.80
// ms/token with every expert already resident -- 38% of throughput, paid
// even when nothing needs fetching.
//
// This removes the trip for hits. `slot_of` is the cache's expert->slot
// table living in VRAM, one row per layer, NOT_RESIDENT for an absent
// expert. The kernel rewrites `sel` in place to slot ids, and appends any
// expert it could not resolve to `misses`. The host reads only `n_miss`
// -- a single counter -- and when it is zero, which is the common case
// once warm, there is nothing to transfer and no sync worth taking.
#define NOT_RESIDENT 0xffffffffu

// Resolve each selected expert to the nine base addresses its weights
// live at, whether that is a VRAM cache slot or host memory.
//
// This is what removes the host from the critical path. Previously the
// host had to learn which experts were absent, copy them, and only then
// launch -- 8.19 ms of sync per token even when nothing was absent,
// because the question itself costs a full barrier 48 times.
//
// Here a miss is not an event: the kernel simply reads the expert where
// it already is. A kernel-side read of host memory runs at 26.71 GB/s
// against 675.63 from VRAM, so a hit is 25x faster -- but a miss costs
// no sync, no gather and no staging, and the measured rate equals what a
// DMA would have achieved anyway.
extern "C" __global__ void resolve_expert_bases(
    const unsigned int* __restrict__ sel,
    const unsigned int* __restrict__ slot_of,
    const unsigned long long* __restrict__ host_base,
    unsigned long long* __restrict__ out,
    unsigned long long pool_base,
    unsigned long long slot_stride,
    const unsigned long long* __restrict__ region_off,
    const unsigned long long* __restrict__ region_len,
    unsigned int n_active,
    unsigned int n_experts,
    unsigned int layer)
{
    const unsigned int i = threadIdx.x;
    if (i >= n_active) return;

    const unsigned int e = sel[i];
    const unsigned int slot = (e < n_experts)
        ? slot_of[(size_t)layer * n_experts + e]
        : 0xffffffffu;

    // Nine bases per expert: gate/up/down x weights/scales/biases.
    #pragma unroll
    for (int r = 0; r < 9; ++r) {
        unsigned long long base;
        if (slot == 0xffffffffu) {
            // Absent: point straight at the artifact in host memory.
            base = host_base[(size_t)layer * n_experts * 9 + (size_t)e * 9 + r];
        } else {
            // Resident: the pool, projection-major so the kernel's own
            // stride arithmetic is unchanged.
            base = pool_base + (size_t)layer * slot_stride
                 + region_off[r] + region_len[r] * slot;
        }
        out[(size_t)i * 9 + r] = base;
    }
}

// Copy an expert from host memory into a VRAM slot, on the device.
//
// The zero-copy path reads an absent expert where it lies, so nothing
// ever filled the cache and every read went over PCIe -- measured as a
// flat 21 tok/s at every budget, which is exactly host-resident speed.
//
// Admission closes that: after the kernels have read what they need, a
// copy kernel promotes the expert so the next token finds it in VRAM.
// It runs on the device, so there is still no host round trip, and on
// the copy stream, so it overlaps the compute that follows.
extern "C" __global__ void admit_expert(
    const unsigned long long* __restrict__ src_bases,
    unsigned long long dst_base,
    const unsigned long long* __restrict__ region_off,
    const unsigned long long* __restrict__ region_len,
    unsigned long long slot_stride,
    unsigned int slot,
    unsigned int which)
{
    // One block per region, so the nine regions copy in parallel.
    const unsigned int r = blockIdx.y;
    if (r >= 9) return;
    const unsigned long long len = region_len[r];
    if (len == 0) return;

    const uint4* src = reinterpret_cast<const uint4*>(
        src_bases[(size_t)which * 9 + r]);
    uint4* dst = reinterpret_cast<uint4*>(
        dst_base + region_off[r] + region_len[r] * slot);

    const size_t n16 = len >> 4;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n16; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}

extern "C" __global__ void map_experts_to_slots(
    unsigned int* __restrict__ sel,
    const unsigned int* __restrict__ slot_of,
    unsigned int* __restrict__ misses,
    unsigned int* __restrict__ n_miss,
    unsigned int n_active,
    unsigned int n_experts,
    unsigned int layer)
{
    const unsigned int i = threadIdx.x;
    if (i == 0) *n_miss = 0;
    __syncthreads();
    if (i >= n_active) return;

    const unsigned int e = sel[i];
    const unsigned int slot = (e < n_experts)
        ? slot_of[(size_t)layer * n_experts + e]
        : NOT_RESIDENT;

    if (slot == NOT_RESIDENT) {
        // Record the expert AND its position, so the host can fill the
        // slot and patch `sel` without re-deriving the order.
        const unsigned int at = atomicAdd(n_miss, 1u);
        misses[at * 2]     = e;
        misses[at * 2 + 1] = i;
        // Left as the expert id; the host overwrites it with the slot it
        // assigns. Reading it before that would address the wrong bytes,
        // which is why the host waits on n_miss before launching.
    } else {
        sel[i] = slot;
    }
}

// Same arithmetic as q4_matvec_batch_h, one difference: each thread
// loads SIXTEEN bytes of packed weight instead of four.
//
// The narrow version issues a 4-byte load per thread. One row of 4096
// columns is 512 packed words, so a 256-thread block retires the row
// in two iterations and has at most 1 KB in flight. An A100 needs far
// more outstanding bytes per block than that to reach its bandwidth,
// and the measured read rate was 150 GB/s against a 1607 GB/s
// roofline -- under a tenth.
//
// uint4 gives each thread four words, so the same row is covered with
// four times the bytes in flight per thread and a single wide
// transaction per thread rather than four narrow ones.
extern "C" __global__ void q4_matvec_batch_wide(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x,
    __half* __restrict__ out,
    OffQ4 p,
    unsigned int batch,
    unsigned int x_stride,
    unsigned int out_stride)
{
    const unsigned int row = blockIdx.x;
    const unsigned int seq = blockIdx.y;
    if (row >= p.rows || seq >= batch) return;

    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int groups_per_row = p.cols / p.group;
    const unsigned int words_per_group = p.group >> 3;
    // Four packed words per thread, so the row is walked in uint4s.
    const unsigned int quads = words_per_row >> 2;

    const uint4* wr4 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned int*>(weights + p.w)
        + (size_t)row * words_per_row);
    const __half* sc = reinterpret_cast<const __half*>(weights + p.s)
        + (size_t)row * groups_per_row;
    const __half* bi = reinterpret_cast<const __half*>(weights + p.b)
        + (size_t)row * groups_per_row;
    const __half* xs = x + (size_t)seq * x_stride;

    float acc = 0.0f;
    for (unsigned int q = tid; q < quads; q += tcount) {
        const uint4 w4 = wr4[q];
        const unsigned int v0 = q << 2;
        const unsigned int ws_[4] = { w4.x, w4.y, w4.z, w4.w };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned int v = v0 + j;
            const unsigned int g = v / words_per_group;
            acc += q4_dot8_off(ws_[j], xs + (v << 3),
                               __half2float(sc[g]), __half2float(bi[g]));
        }
    }
    // Any tail the uint4 loop could not cover, one word at a time.
    for (unsigned int v = (quads << 2) + tid; v < words_per_row; v += tcount) {
        const unsigned int g = v / words_per_group;
        acc += q4_dot8_off(wr4 ? reinterpret_cast<const unsigned int*>(wr4)[v] : 0u,
                           xs + (v << 3),
                           __half2float(sc[g]), __half2float(bi[g]));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float ws2[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) ws2[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const unsigned int nw = (tcount + 31) >> 5;
        float t = 0.0f;
        for (unsigned int i = 0; i < nw; ++i) t += ws2[i];
        if (p.has_bias) {
            t += __half2float(
                reinterpret_cast<const __half*>(weights + p.bias)[row]);
        }
        out[(size_t)seq * out_stride + row] = __float2half(t);
    }
}

// Several rows per block, with the activations staged in shared memory.
//
// q4_gemm_batch_h gives each weight row its own block of 128 threads.
// On a Mistral FFN that is 14336 blocks each reading 2 KB of weight,
// and -- the part that actually costs -- re-reading the activation
// vector from global memory in the innermost loop, once per sequence
// per word. Measured, it is 3% SLOWER than the matvec it was written
// to beat, and step time scales linearly with batch although weights
// are read once per step.
//
// Two changes. Each block now covers GEMM_ROWS rows, so the launch is
// an eighth the size and each block holds enough work to become
// bandwidth-bound rather than launch-bound. And the activations are
// staged in shared memory a K-chunk at a time, so the inner loop reads
// them from there instead of from HBM n*words_per_row times over.
//
// MEASURED, AND IT LOSES. Mistral-7B on an A100, cuBLAS off, so this
// kernel is the step:
//
//   batch   q4_gemm_batch_h   this   ratio
//       1              9102  16563   0.54x
//       4             20250  33261   0.60x
//       8             35104  56123   0.62x
//      16             65690 110883   0.59x
//
// Output is correct at every width; it is purely slower. The cause is
// the row loop inside the word loop: with nrow=8, a thread touches
// eight widely separated weight rows per iteration, so a warp no
// longer reads contiguous addresses within one row and the weight
// loads stop coalescing. Saving the activation re-read cost more in
// weight traffic than it saved, and weights are the larger stream by
// far.
//
// Kept unwired, behind ZERU_TILED_GEMM, as the record of what this
// shape costs. Fixing it means tiling rows ACROSS warps rather than
// inside a thread, so each warp still walks one row contiguously.
//
// The chunk is what makes this fit: a whole activation row would be
// n*cols*2 bytes -- 448 KB for a Mistral FFN at batch 16, against a
// 48 KB block limit -- while a chunk is n*KCHUNK*2 and independent of
// cols.
#define GEMM_ROWS 8
#define GEMM_KCHUNK 512

extern "C" __global__ void q4_gemm_batch_tiled(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x,
    __half* __restrict__ out,
    OffQ4 p,
    unsigned int batch,
    unsigned int x_stride,
    unsigned int out_stride)
{
    const unsigned int row0 = blockIdx.x * GEMM_ROWS;
    const unsigned int tile = blockIdx.y * GEMM_MAXN;
    if (row0 >= p.rows || tile >= batch) return;
    const unsigned int n = min(GEMM_MAXN, batch - tile);
    const unsigned int nrow = min((unsigned int)GEMM_ROWS, p.rows - row0);

    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int groups_per_row = p.cols / p.group;
    const unsigned int words_per_group = p.group >> 3;

    extern __shared__ __half xsh[];

    float acc[GEMM_ROWS][GEMM_MAXN];
    #pragma unroll
    for (unsigned int r = 0; r < GEMM_ROWS; ++r)
        #pragma unroll
        for (unsigned int j = 0; j < GEMM_MAXN; ++j) acc[r][j] = 0.0f;

    // Walk K in chunks. Each chunk is staged once and consumed by every
    // row this block owns, which is where the reuse comes from.
    for (unsigned int c0 = 0; c0 < p.cols; c0 += GEMM_KCHUNK) {
        const unsigned int clen = min((unsigned int)GEMM_KCHUNK, p.cols - c0);
        __syncthreads();
        for (unsigned int j = 0; j < n; ++j) {
            const __half* src = x + (size_t)(tile + j) * x_stride + c0;
            for (unsigned int c = tid; c < clen; c += tcount)
                xsh[j * GEMM_KCHUNK + c] = src[c];
        }
        __syncthreads();

        const unsigned int w0 = c0 >> 3, wlen = clen >> 3;
        for (unsigned int vv = tid; vv < wlen; vv += tcount) {
            const unsigned int v = w0 + vv;
            const unsigned int g = v / words_per_group;
            const unsigned int base = vv << 3;
            for (unsigned int r = 0; r < nrow; ++r) {
                const unsigned int row = row0 + r;
                const unsigned int w =
                    reinterpret_cast<const unsigned int*>(weights + p.w)
                    [(size_t)row * words_per_row + v];
                const float s_v = __half2float(
                    reinterpret_cast<const __half*>(weights + p.s)
                    [(size_t)row * groups_per_row + g]);
                const float b_v = __half2float(
                    reinterpret_cast<const __half*>(weights + p.b)
                    [(size_t)row * groups_per_row + g]);
                float d[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k)
                    d[k] = (float)((w >> (4 * k)) & 0xf) * s_v + b_v;
                for (unsigned int j = 0; j < n; ++j) {
                    const __half* xs = xsh + j * GEMM_KCHUNK + base;
                    float t = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k)
                        t = fmaf(d[k], __half2float(xs[k]), t);
                    acc[r][j] += t;
                }
            }
        }
    }

    // One reduction per (row, sequence) pair this block owns. The
    // shared scratch aliases the staging buffer, which is dead by now.
    __shared__ float ws[32][GEMM_MAXN];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    const unsigned int nw = (tcount + 31) >> 5;
    for (unsigned int r = 0; r < nrow; ++r) {
        __syncthreads();
        for (unsigned int j = 0; j < n; ++j) {
            float a = acc[r][j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                a += __shfl_down_sync(0xffffffff, a, off);
            if (lane == 0) ws[warp][j] = a;
        }
        __syncthreads();
        if (tid < n) {
            float t = 0.0f;
            for (unsigned int i = 0; i < nw; ++i) t += ws[i][tid];
            if (p.has_bias) {
                t += __half2float(
                    reinterpret_cast<const __half*>(weights + p.bias)[row0 + r]);
            }
            out[(size_t)(tile + tid) * out_stride + row0 + r] = __float2half(t);
        }
    }
}

// Rows across WARPS, which is what q4_gemm_batch_tiled got wrong.
//
// That version looped over rows inside each thread, so one thread
// touched eight separated rows per iteration and the warp's loads
// stopped coalescing -- 0.6x. Here warp w owns row row0+w and walks it
// with its 32 lanes, so every load inside a warp is contiguous exactly
// as in q4_gemm_batch_h. The block still covers GEMM_ROWS rows, so the
// launch shrinks and the staged activation chunk is shared by all of
// them.
//
// MEASURED: it recovers the coalescing, and that is all. Against
// q4_gemm_batch_h, cuBLAS off, Mistral-7B on an A100:
//
//   batch   orig   warprow   ratio
//       1   9101     10745   0.84x
//       4  20262     20910   0.96x
//       8  35100     34896   1.00x
//      16  65669     63700   1.03x
//
// So the diagnosis that sent us here was wrong. Removing the
// per-sequence activation re-read buys nothing, because the kernel was
// never waiting on that memory: all three variants converge on about
// 4.3 ms per added sequence, which is the FMA loop on CUDA cores --
// the 2.26 TFLOPS in PLAN-TENSORCORE.md against cuBLAS's 45.96.
//
// Both tiled kernels stay unwired. The default remains
// q4_gemm_batch_h, and the way past 4.3 ms/sequence is tensor cores or
// cuBLAS, not a better memory shape for a compute-bound loop.
extern "C" __global__ void q4_gemm_batch_warprow(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x,
    __half* __restrict__ out,
    OffQ4 p,
    unsigned int batch,
    unsigned int x_stride,
    unsigned int out_stride)
{
    const unsigned int row0 = blockIdx.x * GEMM_ROWS;
    const unsigned int tile = blockIdx.y * GEMM_MAXN;
    if (row0 >= p.rows || tile >= batch) return;
    const unsigned int n = min(GEMM_MAXN, batch - tile);

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31, warp = tid >> 5;
    const unsigned int row = row0 + warp;
    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int groups_per_row = p.cols / p.group;
    const unsigned int words_per_group = p.group >> 3;

    extern __shared__ __half xsh[];

    float acc[GEMM_MAXN];
    #pragma unroll
    for (unsigned int j = 0; j < GEMM_MAXN; ++j) acc[j] = 0.0f;

    const bool live = row < p.rows;
    const unsigned int* wr = reinterpret_cast<const unsigned int*>(weights + p.w)
        + (size_t)(live ? row : 0) * words_per_row;
    const __half* sc = reinterpret_cast<const __half*>(weights + p.s)
        + (size_t)(live ? row : 0) * groups_per_row;
    const __half* bi = reinterpret_cast<const __half*>(weights + p.b)
        + (size_t)(live ? row : 0) * groups_per_row;

    for (unsigned int c0 = 0; c0 < p.cols; c0 += GEMM_KCHUNK) {
        const unsigned int clen = min((unsigned int)GEMM_KCHUNK, p.cols - c0);
        __syncthreads();
        // The whole block stages the chunk, every warp consumes it.
        for (unsigned int j = 0; j < n; ++j) {
            const __half* src = x + (size_t)(tile + j) * x_stride + c0;
            for (unsigned int c = tid; c < clen; c += blockDim.x)
                xsh[j * GEMM_KCHUNK + c] = src[c];
        }
        __syncthreads();
        if (!live) continue;

        const unsigned int w0 = c0 >> 3, wlen = clen >> 3;
        // 32 lanes walking one row: contiguous, as the original was.
        for (unsigned int vv = lane; vv < wlen; vv += 32) {
            const unsigned int v = w0 + vv;
            const unsigned int g = v / words_per_group;
            const float s_v = __half2float(sc[g]);
            const float b_v = __half2float(bi[g]);
            const unsigned int w = wr[v];
            float d[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                d[k] = (float)((w >> (4 * k)) & 0xf) * s_v + b_v;
            const unsigned int base = vv << 3;
            for (unsigned int j = 0; j < n; ++j) {
                const __half* xs = xsh + j * GEMM_KCHUNK + base;
                float t = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k)
                    t = fmaf(d[k], __half2float(xs[k]), t);
                acc[j] += t;
            }
        }
    }

    // Each warp reduces its own row within itself, so no cross-warp
    // scratch and no further barrier is needed.
    if (!live) return;
    for (unsigned int j = 0; j < n; ++j) {
        float a = acc[j];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            a += __shfl_down_sync(0xffffffff, a, off);
        if (lane == 0) {
            if (p.has_bias)
                a += __half2float(
                    reinterpret_cast<const __half*>(weights + p.bias)[row]);
            out[(size_t)(tile + j) * out_stride + row] = __float2half(a);
        }
    }
}

// q, k and v in ONE launch.
//
// They read the same normalised activation and write three separate
// buffers, so they were three launches of the same kernel. At batch 1
// each is far too small to fill an A100 -- 4096 or 1024 blocks of 128
// threads doing one dot product each -- and the measured fixed cost of
// a decode step is 2.04 ms over ~390 launches, about 5.2 us each
// against the 2-3 us a graph launch costs. Half of that is the launch,
// half is the GPU draining between kernels that cannot fill it.
//
// Fusing three into one removes two launches per layer, 64 per step,
// and lets all three projections occupy the machine at once.
//
// blockIdx.x indexes the concatenated row space: rows of q, then k,
// then v. Everything else is per-matrix lookup from the params.
extern "C" __global__ void q4_qkv_fused(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x,
    __half* __restrict__ out_q,
    __half* __restrict__ out_k,
    __half* __restrict__ out_v,
    OffQ4 pq, OffQ4 pk, OffQ4 pv,
    unsigned int batch,
    unsigned int x_stride,
    // Explicit, because a matrix's row count is NOT always the
    // projection width: Qwen3's head_dim is independent of
    // d_model/n_heads, so q's rows and qdim differ and deriving the
    // stride from p.rows wrote every sequence to the wrong offset.
    unsigned int os_q, unsigned int os_k, unsigned int os_v)
{
    const unsigned int row_all = blockIdx.x;
    const unsigned int seq = blockIdx.y;
    if (seq >= batch) return;

    // Which of the three matrices does this block belong to?
    OffQ4 p;
    __half* out;
    unsigned int row, out_stride;
    if (row_all < pq.rows) {
        p = pq; out = out_q; row = row_all; out_stride = os_q;
    } else if (row_all < pq.rows + pk.rows) {
        p = pk; out = out_k; row = row_all - pq.rows; out_stride = os_k;
    } else if (row_all < pq.rows + pk.rows + pv.rows) {
        p = pv; out = out_v; row = row_all - pq.rows - pk.rows;
        out_stride = os_v;
    } else {
        return;
    }

    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int groups_per_row = p.cols / p.group;
    const unsigned int words_per_group = p.group >> 3;

    const unsigned int* wr =
        reinterpret_cast<const unsigned int*>(weights + p.w)
        + (size_t)row * words_per_row;
    const __half* sc = reinterpret_cast<const __half*>(weights + p.s)
        + (size_t)row * groups_per_row;
    const __half* bi = reinterpret_cast<const __half*>(weights + p.b)
        + (size_t)row * groups_per_row;
    const __half* xs = x + (size_t)seq * x_stride;

    float acc = 0.0f;
    for (unsigned int v = tid; v < words_per_row; v += tcount) {
        const unsigned int g = v / words_per_group;
        acc += q4_dot8_off(wr[v], xs + (v << 3),
                           __half2float(sc[g]), __half2float(bi[g]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float ws[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const unsigned int nw = (tcount + 31) >> 5;
        float t = 0.0f;
        for (unsigned int i = 0; i < nw; ++i) t += ws[i];
        if (p.has_bias) {
            t += __half2float(
                reinterpret_cast<const __half*>(weights + p.bias)[row]);
        }
        out[(size_t)seq * out_stride + row] = __float2half(t);
    }
}

// Batch-1 matvec with several rows in flight per warp.
//
// q4_matvec_batch_h gives one row to one block of 128 threads. A
// 4096-column row is 512 packed words, so each thread issues four
// 4-byte loads -- 16 bytes total, in four dependent iterations -- and
// then waits. Measured end to end that path reads weights at 562 GB/s
// against a 1935 GB/s roofline, and vLLM reaches 911. The kernel is
// latency-bound, not bandwidth-bound: there is nothing in flight to
// cover the next load's latency.
//
// Here one warp owns ROWS_PER_WARP rows and interleaves them. Lane l
// reads word l of every row before advancing, so each lane has
// ROWS_PER_WARP independent loads outstanding and the warp still reads
// each row contiguously -- the coalescing that q4_gemm_batch_tiled
// destroyed by looping rows inside a thread.
#define MV_ROWS_PER_WARP 4

extern "C" __global__ void q4_matvec_rows(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x,
    __half* __restrict__ out,
    OffQ4 p,
    unsigned int batch,
    unsigned int x_stride,
    unsigned int out_stride)
{
    const unsigned int warps_per_block = blockDim.x >> 5;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31;
    const unsigned int seq = blockIdx.y;
    if (seq >= batch) return;

    const unsigned int row0 =
        (blockIdx.x * warps_per_block + warp) * MV_ROWS_PER_WARP;
    if (row0 >= p.rows) return;

    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int groups_per_row = p.cols / p.group;
    const unsigned int words_per_group = p.group >> 3;
    const __half* xs = x + (size_t)seq * x_stride;

    const unsigned int* wbase =
        reinterpret_cast<const unsigned int*>(weights + p.w);
    const __half* sbase = reinterpret_cast<const __half*>(weights + p.s);
    const __half* bbase = reinterpret_cast<const __half*>(weights + p.b);

    float acc[MV_ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < MV_ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    const unsigned int nrow = min((unsigned int)MV_ROWS_PER_WARP, p.rows - row0);

    for (unsigned int v = lane; v < words_per_row; v += 32) {
        const unsigned int g = v / words_per_group;
        const __half* xp = xs + (v << 3);
        // Issue every row's load for this word before consuming any of
        // them, so the latencies overlap instead of serialising.
        unsigned int w[MV_ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < MV_ROWS_PER_WARP; ++r) {
            const unsigned int row = row0 + r;
            w[r] = (r < (int)nrow)
                ? wbase[(size_t)row * words_per_row + v] : 0u;
        }
        #pragma unroll
        for (int r = 0; r < MV_ROWS_PER_WARP; ++r) {
            if (r >= (int)nrow) break;
            const unsigned int row = row0 + r;
            acc[r] += q4_dot8_off(
                w[r], xp,
                __half2float(sbase[(size_t)row * groups_per_row + g]),
                __half2float(bbase[(size_t)row * groups_per_row + g]));
        }
    }

    #pragma unroll
    for (int r = 0; r < MV_ROWS_PER_WARP; ++r) {
        if (r >= (int)nrow) break;
        float a = acc[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            a += __shfl_down_sync(0xffffffff, a, off);
        if (lane == 0) {
            const unsigned int row = row0 + r;
            if (p.has_bias)
                a += __half2float(
                    reinterpret_cast<const __half*>(weights + p.bias)[row]);
            out[(size_t)seq * out_stride + row] = __float2half(a);
        }
    }
}

// Dequantise with half2 arithmetic instead of float.
//
// The measurement that led here: at batch 1 the GPU is 98% busy and
// the clocks are at maximum, so the step is not waiting on memory --
// 4066 MB in 8.95 ms is 457 GB/s against a 1935 roofline, but the SMs
// are saturated. The cost is the unpack, not the read.
//
// q4_dot8_off converts every nibble to f32 and accumulates in f32:
// per 8 weights that is 8 shifts, 8 int-to-float converts, 16 FMA and
// 8 adds, roughly three times the arithmetic of the dot product it
// serves. An A100 issues half2 FMA at twice the f32 rate, so doing
// the same work in half2 halves the instruction count on the path
// that is actually saturated.
__device__ __forceinline__ float q4_dot8_h2(
    unsigned int word, const __half* xp, __half s, __half b)
{
    const __half2* x2 = reinterpret_cast<const __half2*>(xp);
    const __half2 s2 = __half2half2(s);
    const __half2 b2 = __half2half2(b);
    __half2 acc = __floats2half2_rn(0.0f, 0.0f);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        // Two nibbles -> one half2, without going through f32.
        const __half2 n2 = __floats2half2_rn(
            (float)((word >> (8*k))     & 0xF),
            (float)((word >> (8*k + 4)) & 0xF));
        // w = n*s + b, then acc += w * x, both as half2.
        const __half2 w2 = __hfma2(n2, s2, b2);
        acc = __hfma2(w2, x2[k], acc);
    }
    const float2 f = __half22float2(acc);
    return f.x + f.y;
}

extern "C" __global__ void q4_matvec_h2(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x,
    __half* __restrict__ out,
    OffQ4 p,
    unsigned int batch,
    unsigned int x_stride,
    unsigned int out_stride)
{
    const unsigned int row = blockIdx.x;
    const unsigned int seq = blockIdx.y;
    if (row >= p.rows || seq >= batch) return;

    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int groups_per_row = p.cols / p.group;
    const unsigned int words_per_group = p.group >> 3;

    const unsigned int* wr =
        reinterpret_cast<const unsigned int*>(weights + p.w)
        + (size_t)row * words_per_row;
    const __half* sc = reinterpret_cast<const __half*>(weights + p.s)
        + (size_t)row * groups_per_row;
    const __half* bi = reinterpret_cast<const __half*>(weights + p.b)
        + (size_t)row * groups_per_row;
    const __half* xs = x + (size_t)seq * x_stride;

    float acc = 0.0f;
    for (unsigned int v = tid; v < words_per_row; v += tcount) {
        const unsigned int g = v / words_per_group;
        acc += q4_dot8_h2(wr[v], xs + (v << 3), sc[g], bi[g]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float ws[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const unsigned int nw = (tcount + 31) >> 5;
        float t = 0.0f;
        for (unsigned int i = 0; i < nw; ++i) t += ws[i];
        if (p.has_bias)
            t += __half2float(
                reinterpret_cast<const __half*>(weights + p.bias)[row]);
        out[(size_t)seq * out_stride + row] = __float2half(t);
    }
}

// Re-stride a GEMM result whose row count is smaller than the buffer
// stride it must land in.
//
// `vocab` is padded in some artifacts -- Mistral reports 32768 while
// the lm_head has 32000 real rows -- and hgemm_rowmajor writes with
// ldc = rows. Everything downstream reads logits with stride vocab,
// so the sequences overlap and produce fluent tokens from the wrong
// offsets. This copies [n][rows] into [n][stride] and zeroes the
// padding, which must be zero rather than stale because argmax runs
// over the full padded width.
extern "C" __global__ void restride_logits(
    const __half* __restrict__ src,   // [n][rows], packed
    __half* __restrict__ dst,         // [n][stride]
    unsigned int rows,
    unsigned int stride,
    unsigned int n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * stride) return;
    const unsigned int seq = i / stride;
    const unsigned int col = i % stride;
    // -inf for the padding: argmax must never select a padded slot,
    // and zero would be a plausible logit.
    dst[i] = (col < rows) ? src[(size_t)seq * rows + col]
                          : __float2half(-65504.0f);
}
