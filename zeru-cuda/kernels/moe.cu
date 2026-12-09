// Fused MoE expert kernels, the CUDA twin of zeru-metal's moe_gate_up /
// moe_down / moe_reduce.
//
// A single expert matvec reads 1.18 MB, which at 1607 GB/s is 0.7 us --
// well under the ~12 us kernel launch cost measured on this A100. Issuing
// one launch per expert per matrix would spend 15 ms per token on launches
// alone. These kernels process all selected experts in one launch, with
// the router's choice read from device memory.

#include <cuda_fp16.h>
#include <cstdint>

struct MoeParams {
    unsigned int d_model;
    unsigned int ffn_dim;
    unsigned int group_size;
    unsigned int n_active;
};

// Dequantise 8 nibbles from one uint32 against 8 activations.
// Unpack 8 nibbles and dot them with 8 activations.
//
// A control kernel reading the same bytes without unpacking reaches
// 1092 GB/s where this kernel manages 428, so the unpack arithmetic is the
// critical path on an A100 -- the opposite of the Metal backend, where the
// same code was memory-bound.
//
// TRIED AND REVERTED: `__byte_perm` nibble extraction with `half2`
// accumulation. Measured 428.7 GB/s, i.e. exactly no change, while
// pushing the MoE chain's error from 0.036% to 0.255% because the f16
// accumulator loses precision over 2048 terms. Faster unpacking does not
// help if the bottleneck is elsewhere in the dependency chain, and the
// precision cost was real. Kept the straightforward version.

__device__ __forceinline__ float q4_dot8(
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

// Stage 1: silu(gate(x)) * up(x) for every selected expert.
// Grid is (ffn_dim, n_active): one block per output row per expert.
// ROWS_PER_BLOCK rows per block, so each thread issues several independent
// loads instead of one.
//
// With one row per block and 32 threads, each thread read 2 uint4 and the
// block was a single warp -- it stalled entirely on its own loads with no
// other warp in the block to cover them. Measured 428 GB/s against a 1607
// GB/s roofline, and performance fell monotonically as threads increased,
// which is the signature of too little work per thread rather than too
// little parallelism (there were already 8192 blocks for 108 SMs).
#define ROWS_PER_BLOCK 4

extern "C" __global__ void moe_gate_up(
    const uint4* __restrict__ w_gate, const __half* __restrict__ s_gate,
    const __half* __restrict__ b_gate,
    const uint4* __restrict__ w_up,   const __half* __restrict__ s_up,
    const __half* __restrict__ b_up,
    const __half* __restrict__ x,
    const unsigned int* __restrict__ sel,
    __half* __restrict__ acts,
    MoeParams p)
{
    const unsigned int row_base = blockIdx.x * ROWS_PER_BLOCK;
    const unsigned int slot = blockIdx.y;
    if (row_base >= p.ffn_dim || slot >= p.n_active) return;

    const unsigned int expert = sel[slot];
    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.d_model >> 3;
    const unsigned int quads = words_per_row >> 2;
    const unsigned int groups_per_row = p.d_model / p.group_size;
    const unsigned int words_per_group = p.group_size >> 3;

    // Expert e occupies rows [e*ffn_dim, (e+1)*ffn_dim) of the stacked buffer.
    const size_t wrow = (size_t)expert * p.ffn_dim + row_base;
    const uint4* wg = w_gate + wrow * quads;
    const uint4* wu = w_up   + wrow * quads;
    const __half* sg = s_gate + wrow * groups_per_row;
    const __half* bg = b_gate + wrow * groups_per_row;
    const __half* su = s_up   + wrow * groups_per_row;
    const __half* bu = b_up   + wrow * groups_per_row;

    const unsigned int nrows = min((unsigned int)ROWS_PER_BLOCK,
                                   p.ffn_dim - row_base);

    float acc_g[ROWS_PER_BLOCK], acc_u[ROWS_PER_BLOCK];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_BLOCK; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }

    for (unsigned int q = tid; q < quads; q += tcount) {
        // Issue every row's loads before consuming any, so they overlap.
        uint4 pg[ROWS_PER_BLOCK], pu[ROWS_PER_BLOCK];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_BLOCK; ++r) {
            if ((unsigned)r < nrows) {
                pg[r] = wg[(size_t)r * quads + q];
                pu[r] = wu[(size_t)r * quads + q];
            }
        }
        const unsigned int vbase = q << 2;
        #pragma unroll
        for (unsigned int j = 0; j < 4; ++j) {
            const unsigned int v = vbase + j;
            const unsigned int g = v / words_per_group;
            const __half* xp = x + (v << 3);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_BLOCK; ++r) {
                if ((unsigned)r >= nrows) continue;
                const uint4 a = pg[r], b = pu[r];
                const unsigned int gw = (j==0)?a.x:(j==1)?a.y:(j==2)?a.z:a.w;
                const unsigned int uw = (j==0)?b.x:(j==1)?b.y:(j==2)?b.z:b.w;
                const size_t gi = (size_t)r * groups_per_row + g;
                acc_g[r] += q4_dot8(gw, xp, __half2float(sg[gi]), __half2float(bg[gi]));
                acc_u[r] += q4_dot8(uw, xp, __half2float(su[gi]), __half2float(bu[gi]));
            }
        }
    }

    __shared__ float sg_sh[ROWS_PER_BLOCK][32], su_sh[ROWS_PER_BLOCK][32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    const unsigned int nw = (tcount + 31) >> 5;

    #pragma unroll
    for (int r = 0; r < ROWS_PER_BLOCK; ++r) {
        float g = acc_g[r], u = acc_u[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g += __shfl_down_sync(0xffffffff, g, off);
            u += __shfl_down_sync(0xffffffff, u, off);
        }
        if (lane == 0) { sg_sh[r][warp] = g; su_sh[r][warp] = u; }
    }
    __syncthreads();

    if (tid < nrows) {
        const unsigned int r = tid;
        float tg = 0.0f, tu = 0.0f;
        for (unsigned int i = 0; i < nw; ++i) { tg += sg_sh[r][i]; tu += su_sh[r][i]; }
        acts[(size_t)slot * p.ffn_dim + row_base + r] =
            __float2half((tg / (1.0f + __expf(-tg))) * tu);
    }
}

// Stage 2: down projection, one block per (row-pair, expert).
// Two rows per block for the same reason as the Metal version: a down row
// is half the length of a gate_up row, so pairing doubles the sequential
// run each block reads.
extern "C" __global__ void moe_down(
    const uint4* __restrict__ w_down, const __half* __restrict__ s_down,
    const __half* __restrict__ b_down,
    const __half* __restrict__ acts,
    const unsigned int* __restrict__ sel,
    float* __restrict__ partials,
    MoeParams p)
{
    const unsigned int row0 = blockIdx.x << 1;
    const unsigned int slot = blockIdx.y;
    if (row0 >= p.d_model || slot >= p.n_active) return;
    const bool have1 = (row0 + 1) < p.d_model;

    const unsigned int expert = sel[slot];
    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.ffn_dim >> 3;
    const unsigned int quads = words_per_row >> 2;
    const unsigned int groups_per_row = p.ffn_dim / p.group_size;
    const unsigned int words_per_group = p.group_size >> 3;

    const size_t wrow = (size_t)expert * p.d_model + row0;
    const uint4* wd  = w_down + wrow * quads;
    const uint4* wd1 = wd + quads;
    const __half* sd  = s_down + wrow * groups_per_row;
    const __half* bd  = b_down + wrow * groups_per_row;
    const __half* sd1 = sd + groups_per_row;
    const __half* bd1 = bd + groups_per_row;
    const __half* a = acts + (size_t)slot * p.ffn_dim;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (unsigned int q = tid; q < quads; q += tcount) {
        const uint4 k0 = wd[q];
        const uint4 k1 = have1 ? wd1[q] : make_uint4(0,0,0,0);
        const unsigned int vbase = q << 2;
        #pragma unroll
        for (unsigned int j = 0; j < 4; ++j) {
            const unsigned int v = vbase + j;
            const unsigned int g = v / words_per_group;
            const __half* ap = a + (v << 3);
            const unsigned int w0 = (j==0)?k0.x:(j==1)?k0.y:(j==2)?k0.z:k0.w;
            acc0 += q4_dot8(w0, ap, __half2float(sd[g]), __half2float(bd[g]));
            if (have1) {
                const unsigned int w1 = (j==0)?k1.x:(j==1)?k1.y:(j==2)?k1.z:k1.w;
                acc1 += q4_dot8(w1, ap, __half2float(sd1[g]), __half2float(bd1[g]));
            }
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
        partials[(size_t)slot * p.d_model + row0] = t0;
        if (have1) partials[(size_t)slot * p.d_model + row0 + 1] = t1;
    }
}

// Stage 3: weighted sum of partials into the residual stream.
extern "C" __global__ void moe_reduce(
    const float* __restrict__ partials,
    const float* __restrict__ wts,
    __half* __restrict__ residual,
    MoeParams p)
{
    const unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= p.d_model) return;
    float total = 0.0f;
    for (unsigned int s = 0; s < p.n_active; ++s) {
        total += wts[s] * partials[(size_t)s * p.d_model + row];
    }
    residual[row] = __float2half(__half2float(residual[row]) + total);
}
