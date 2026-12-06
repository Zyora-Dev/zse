// 4-bit matvec in the MLX/affine format, the CUDA twin of
// zeru-metal's q4_mlx_matvec.
//
// Format (identical to the Metal side, so artifacts are portable):
//   value  = nibble * scale + bias
//   packed = 8 nibbles per uint32, little-endian (nibble i at bits 4i..4i+4)
//   scales and biases: one f16 pair per `group_size` weights along the row
//
// Decode is batch-1: each weight is read once for a single multiply-add, so
// arithmetic intensity is ~0.5 FLOP/byte and this is purely memory-bound.
// Measured A100 roofline: 1607 GB/s.

#include <cuda_fp16.h>
#include <cstdint>

struct Q4Params {
    unsigned int n_rows;
    unsigned int n_cols;
    unsigned int group_size;
};

// One block per output row; threads split the row and reduce.
//
// Metal used 32 threads per threadgroup here because an M5 core is narrow.
// The A100 has 108 SMs and far more memory parallelism, so the block size
// is swept separately rather than inherited.
extern "C" __global__ void q4_mlx_matvec(
    const uint4* __restrict__ w,       // [n_rows][n_cols/32] as uint4
    const __half* __restrict__ scales, // [n_rows][n_cols/group]
    const __half* __restrict__ biases,
    const __half* __restrict__ x,      // [n_cols]
    float* __restrict__ out,           // [n_rows]
    Q4Params p)
{
    const unsigned int row = blockIdx.x;
    if (row >= p.n_rows) return;

    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.n_cols >> 3;      // uint32 words
    const unsigned int quads_per_row = words_per_row >> 2; // uint4 loads
    const unsigned int groups_per_row = p.n_cols / p.group_size;
    const unsigned int words_per_group = p.group_size >> 3;

    const uint4* wr = w + (size_t)row * quads_per_row;
    const __half* sc = scales + (size_t)row * groups_per_row;
    const __half* bi = biases + (size_t)row * groups_per_row;

    float acc = 0.0f;
    for (unsigned int q = tid; q < quads_per_row; q += tcount) {
        const uint4 packed = wr[q];
        const unsigned int vbase = q << 2;

        #pragma unroll
        for (unsigned int j = 0; j < 4; ++j) {
            const unsigned int v = vbase + j;
            const unsigned int g = v / words_per_group;
            const float s = __half2float(sc[g]);
            const float b = __half2float(bi[g]);

            // Eight activations for these eight nibbles.
            const __half2* x2 = reinterpret_cast<const __half2*>(x + (v << 3));
            float xs[8];
            float sum_x = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __half22float2(x2[k]);
                xs[2*k] = f.x; xs[2*k+1] = f.y;
                sum_x += f.x + f.y;
            }

            const unsigned int word = (j == 0) ? packed.x : (j == 1) ? packed.y
                                    : (j == 2) ? packed.z : packed.w;
            float nx = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                nx += (float)((word >> (4*k)) & 0xF) * xs[k];
            }
            // sum((n*s + b) * x) = s*sum(n*x) + b*sum(x)
            acc = fmaf(s, nx, fmaf(b, sum_x, acc));
        }
    }

    // Warp reduction, then across warps in shared memory.
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
    }

    __shared__ float warp_sums[32];
    const unsigned int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) warp_sums[warp] = acc;
    __syncthreads();

    if (tid == 0) {
        const unsigned int nwarps = (tcount + 31) >> 5;
        float total = 0.0f;
        for (unsigned int i = 0; i < nwarps; ++i) total += warp_sums[i];
        out[row] = total;
    }
}
