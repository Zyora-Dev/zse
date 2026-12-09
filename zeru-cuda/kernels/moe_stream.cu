// Control: read exactly the bytes moe_gate_up reads, do almost nothing
// with them. If this also lands near 428 GB/s then the limit is the access
// pattern; if it reaches the 1607 GB/s roofline then the limit is the
// dequantisation arithmetic.
#include <cstdint>

extern "C" __global__ void moe_stream_control(
    const uint4* __restrict__ w_gate,
    const uint4* __restrict__ w_up,
    const unsigned int* __restrict__ sel,
    float* __restrict__ sink,
    unsigned int ffn_dim, unsigned int d_model, unsigned int n_active)
{
    const unsigned int row  = blockIdx.x;
    const unsigned int slot = blockIdx.y;
    if (row >= ffn_dim || slot >= n_active) return;

    const unsigned int expert = sel[slot];
    const unsigned int quads = (d_model >> 3) >> 2;
    const size_t wrow = (size_t)expert * ffn_dim + row;
    const uint4* wg = w_gate + wrow * quads;
    const uint4* wu = w_up   + wrow * quads;

    uint4 acc = make_uint4(0,0,0,0);
    for (unsigned int q = threadIdx.x; q < quads; q += blockDim.x) {
        uint4 a = wg[q], b = wu[q];
        acc.x ^= a.x ^ b.x; acc.y ^= a.y ^ b.y;
        acc.z ^= a.z ^ b.z; acc.w ^= a.w ^ b.w;
    }
    if (row == 0 && slot == 0 && threadIdx.x == 0) {
        sink[0] = (float)(acc.x + acc.y + acc.z + acc.w);
    }
}
