// Batched Q4 matvec: the experiment the throughput equation asks for.
//
// Two ways to apply one weight matrix to B input vectors:
//
//   naive  -- B independent passes, each rereading the whole matrix from
//             HBM. Moves B * weight_bytes.
//   tiled  -- one pass that loads each weight block once and applies it to
//             all B vectors while the block is in registers. Moves
//             weight_bytes regardless of B.
//
// If the tiled version shows no advantage, the kernel is not actually
// getting the reuse the arithmetic predicts, and batching will not help
// however many sequences are queued.

#include <cuda_fp16.h>
#include <cstdint>

struct BatchParams {
    unsigned long long w;   // byte offsets into the weights buffer
    unsigned long long s;
    unsigned long long b;
    unsigned int rows;
    unsigned int cols;
    unsigned int group;
    unsigned int batch;
};

__device__ __forceinline__ void unpack8(unsigned int word, float* n)
{
    #pragma unroll
    for (int k = 0; k < 8; ++k) n[k] = (float)((word >> (4*k)) & 0xF);
}

// One block per (row, sequence). Each block rereads the row for its own
// sequence, so total traffic scales with batch.
extern "C" __global__ void q4_matvec_naive(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x,      // [batch][cols]
    float* __restrict__ out,           // [batch][rows]
    BatchParams p)
{
    const unsigned int row = blockIdx.x;
    const unsigned int seq = blockIdx.y;
    if (row >= p.rows || seq >= p.batch) return;

    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int quads = words_per_row >> 2;
    const unsigned int groups_per_row = p.cols / p.group;
    const unsigned int words_per_group = p.group >> 3;

    const uint4* wr = reinterpret_cast<const uint4*>(weights + p.w)
                    + (size_t)row * quads;
    const __half* sc = reinterpret_cast<const __half*>(weights + p.s)
                     + (size_t)row * groups_per_row;
    const __half* bi = reinterpret_cast<const __half*>(weights + p.b)
                     + (size_t)row * groups_per_row;
    const __half* xs = x + (size_t)seq * p.cols;

    float acc = 0.0f;
    for (unsigned int q = tid; q < quads; q += tcount) {
        const uint4 packed = wr[q];
        const unsigned int vbase = q << 2;
        #pragma unroll
        for (unsigned int j = 0; j < 4; ++j) {
            const unsigned int v = vbase + j;
            const unsigned int g = v / words_per_group;
            const float sf = __half2float(sc[g]);
            const float bf = __half2float(bi[g]);
            const unsigned int word = (j==0)?packed.x:(j==1)?packed.y
                                    :(j==2)?packed.z:packed.w;
            float n[8];
            unpack8(word, n);
            const __half* xp = xs + (v << 3);
            float nx = 0.0f, sx = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float xv = __half2float(xp[k]);
                nx += n[k] * xv;
                sx += xv;
            }
            acc = fmaf(sf, nx, fmaf(bf, sx, acc));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float ws[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const unsigned int nw = (tcount + 31) >> 5;
        float t = 0.0f;
        for (unsigned int i = 0; i < nw; ++i) t += ws[i];
        out[(size_t)seq * p.rows + row] = t;
    }
}

// One block per row. The weight block is loaded ONCE and applied to every
// sequence while it is still in registers, so traffic is independent of
// batch. MAX_BATCH bounds the per-thread accumulator.
#define MAX_BATCH 16

extern "C" __global__ void q4_matvec_tiled(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x,
    float* __restrict__ out,
    BatchParams p)
{
    const unsigned int row = blockIdx.x;
    if (row >= p.rows) return;
    const unsigned int batch = min(p.batch, (unsigned int)MAX_BATCH);

    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int quads = words_per_row >> 2;
    const unsigned int groups_per_row = p.cols / p.group;
    const unsigned int words_per_group = p.group >> 3;

    const uint4* wr = reinterpret_cast<const uint4*>(weights + p.w)
                    + (size_t)row * quads;
    const __half* sc = reinterpret_cast<const __half*>(weights + p.s)
                     + (size_t)row * groups_per_row;
    const __half* bi = reinterpret_cast<const __half*>(weights + p.b)
                     + (size_t)row * groups_per_row;

    float acc[MAX_BATCH];
    #pragma unroll
    for (int i = 0; i < MAX_BATCH; ++i) acc[i] = 0.0f;

    for (unsigned int q = tid; q < quads; q += tcount) {
        // One load, reused across every sequence below.
        const uint4 packed = wr[q];
        const unsigned int vbase = q << 2;
        #pragma unroll
        for (unsigned int j = 0; j < 4; ++j) {
            const unsigned int v = vbase + j;
            const unsigned int g = v / words_per_group;
            const float sf = __half2float(sc[g]);
            const float bf = __half2float(bi[g]);
            const unsigned int word = (j==0)?packed.x:(j==1)?packed.y
                                    :(j==2)?packed.z:packed.w;
            float n[8];
            unpack8(word, n);

            for (unsigned int s = 0; s < batch; ++s) {
                const __half* xp = x + (size_t)s * p.cols + (v << 3);
                float nx = 0.0f, sx = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float xv = __half2float(xp[k]);
                    nx += n[k] * xv;
                    sx += xv;
                }
                acc[s] = fmaf(sf, nx, fmaf(bf, sx, acc[s]));
            }
        }
    }

    __shared__ float ws[MAX_BATCH][32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    const unsigned int nw = (tcount + 31) >> 5;
    for (unsigned int s = 0; s < batch; ++s) {
        float a = acc[s];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffff, a, off);
        if (lane == 0) ws[s][warp] = a;
    }
    __syncthreads();
    if (tid < batch) {
        float t = 0.0f;
        for (unsigned int i = 0; i < nw; ++i) t += ws[tid][i];
        out[(size_t)tid * p.rows + row] = t;
    }
}
