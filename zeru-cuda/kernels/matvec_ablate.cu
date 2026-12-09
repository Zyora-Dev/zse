// What inside the dequantising matvec actually costs?
//
// Four variants on identical shapes, grid and block size, differing only
// in how much work happens per loaded byte. Each writes an observable
// result so the compiler cannot elide the work.
//
//   v1_load      load packed weights, checksum them
//   v2_unpack    + extract nibbles and apply scale/bias
//   v3_dot       + multiply by activations (the full kernel)
//   v4_novec     v3 with scalar instead of uint4 loads
//
// The gaps between these separate memory cost from unpack cost from the
// dot product, rather than inferring it.

#include <cuda_fp16.h>
#include <cstdint>

struct AbParams {
    unsigned long long w, s, b;
    unsigned int rows, cols, group;
};

#define REDUCE_AND_STORE(val)                                            \
    {                                                                    \
        float _a = (val);                                                \
        _Pragma("unroll")                                                \
        for (int _o = 16; _o > 0; _o >>= 1)                              \
            _a += __shfl_down_sync(0xffffffff, _a, _o);                  \
        __shared__ float _ws[32];                                        \
        const unsigned int _lane = tid & 31, _warp = tid >> 5;           \
        if (_lane == 0) _ws[_warp] = _a;                                 \
        __syncthreads();                                                 \
        if (tid == 0) {                                                  \
            const unsigned int _nw = (tcount + 31) >> 5;                 \
            float _t = 0.0f;                                             \
            for (unsigned int _i = 0; _i < _nw; ++_i) _t += _ws[_i];     \
            out[row] = _t;                                               \
        }                                                                \
    }

// 1: just move the bytes.
extern "C" __global__ void v1_load(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x, float* __restrict__ out, AbParams p)
{
    const unsigned int row = blockIdx.x;
    if (row >= p.rows) return;
    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int quads = (p.cols >> 3) >> 2;
    const uint4* wr = reinterpret_cast<const uint4*>(weights + p.w)
                    + (size_t)row * quads;

    unsigned int acc = 0;
    for (unsigned int q = tid; q < quads; q += tcount) {
        const uint4 v = wr[q];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    REDUCE_AND_STORE((float)acc);
    (void)x;
}

// 2: unpack nibbles and apply scale/bias, but no activations.
extern "C" __global__ void v2_unpack(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x, float* __restrict__ out, AbParams p)
{
    const unsigned int row = blockIdx.x;
    if (row >= p.rows) return;
    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int quads = words_per_row >> 2;
    const unsigned int gpr = p.cols / p.group;
    const unsigned int wpg = p.group >> 3;
    const uint4* wr = reinterpret_cast<const uint4*>(weights + p.w)
                    + (size_t)row * quads;
    const __half* sc = reinterpret_cast<const __half*>(weights + p.s)
                     + (size_t)row * gpr;
    const __half* bi = reinterpret_cast<const __half*>(weights + p.b)
                     + (size_t)row * gpr;

    float acc = 0.0f;
    for (unsigned int q = tid; q < quads; q += tcount) {
        const uint4 packed = wr[q];
        const unsigned int vbase = q << 2;
        #pragma unroll
        for (unsigned int j = 0; j < 4; ++j) {
            const unsigned int v = vbase + j;
            const unsigned int g = v / wpg;
            const float sf = __half2float(sc[g]);
            const float bf = __half2float(bi[g]);
            const unsigned int word = (j==0)?packed.x:(j==1)?packed.y
                                    :(j==2)?packed.z:packed.w;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc += fmaf((float)((word >> (4*k)) & 0xF), sf, bf);
            }
        }
    }
    REDUCE_AND_STORE(acc);
    (void)x;
}

// 3: the full kernel, including activations.
extern "C" __global__ void v3_dot(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x, float* __restrict__ out, AbParams p)
{
    const unsigned int row = blockIdx.x;
    if (row >= p.rows) return;
    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int quads = words_per_row >> 2;
    const unsigned int gpr = p.cols / p.group;
    const unsigned int wpg = p.group >> 3;
    const uint4* wr = reinterpret_cast<const uint4*>(weights + p.w)
                    + (size_t)row * quads;
    const __half* sc = reinterpret_cast<const __half*>(weights + p.s)
                     + (size_t)row * gpr;
    const __half* bi = reinterpret_cast<const __half*>(weights + p.b)
                     + (size_t)row * gpr;

    float acc = 0.0f;
    for (unsigned int q = tid; q < quads; q += tcount) {
        const uint4 packed = wr[q];
        const unsigned int vbase = q << 2;
        #pragma unroll
        for (unsigned int j = 0; j < 4; ++j) {
            const unsigned int v = vbase + j;
            const unsigned int g = v / wpg;
            const float sf = __half2float(sc[g]);
            const float bf = __half2float(bi[g]);
            const unsigned int word = (j==0)?packed.x:(j==1)?packed.y
                                    :(j==2)?packed.z:packed.w;
            const __half2* x2 =
                reinterpret_cast<const __half2*>(x + (v << 3));
            float nx = 0.0f, sx = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __half22float2(x2[k]);
                const float a0 = (float)((word >> (8*k))     & 0xF);
                const float a1 = (float)((word >> (8*k + 4)) & 0xF);
                nx += a0 * f.x + a1 * f.y;
                sx += f.x + f.y;
            }
            acc = fmaf(sf, nx, fmaf(bf, sx, acc));
        }
    }
    REDUCE_AND_STORE(acc);
}

// 4: v3 with scalar uint loads instead of uint4.
extern "C" __global__ void v4_novec(
    const unsigned char* __restrict__ weights,
    const __half* __restrict__ x, float* __restrict__ out, AbParams p)
{
    const unsigned int row = blockIdx.x;
    if (row >= p.rows) return;
    const unsigned int tid = threadIdx.x, tcount = blockDim.x;
    const unsigned int words_per_row = p.cols >> 3;
    const unsigned int gpr = p.cols / p.group;
    const unsigned int wpg = p.group >> 3;
    const unsigned int* wr = reinterpret_cast<const unsigned int*>(weights + p.w)
                           + (size_t)row * words_per_row;
    const __half* sc = reinterpret_cast<const __half*>(weights + p.s)
                     + (size_t)row * gpr;
    const __half* bi = reinterpret_cast<const __half*>(weights + p.b)
                     + (size_t)row * gpr;

    float acc = 0.0f;
    for (unsigned int v = tid; v < words_per_row; v += tcount) {
        const unsigned int word = wr[v];
        const unsigned int g = v / wpg;
        const float sf = __half2float(sc[g]);
        const float bf = __half2float(bi[g]);
        const __half2* x2 = reinterpret_cast<const __half2*>(x + (v << 3));
        float nx = 0.0f, sx = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __half22float2(x2[k]);
            const float a0 = (float)((word >> (8*k))     & 0xF);
            const float a1 = (float)((word >> (8*k + 4)) & 0xF);
            nx += a0 * f.x + a1 * f.y;
            sx += f.x + f.y;
        }
        acc = fmaf(sf, nx, fmaf(bf, sx, acc));
    }
    REDUCE_AND_STORE(acc);
}
