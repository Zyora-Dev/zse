// Pure streaming read: establishes the measured roofline every memory-bound
// kernel is compared against. Written as CUDA C and compiled to PTX by
// nvcc; the engine loads the PTX at runtime through the driver API.
#include <cstdint>

extern "C" __global__ void stream_read(const uint4* __restrict__ src,
                                       float* __restrict__ sink,
                                       unsigned int n4)
{
    uint4 acc = make_uint4(0,0,0,0);
    unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        uint4 v = src[i];
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        sink[0] = (float)(acc.x + acc.y + acc.z + acc.w);
    }
}
