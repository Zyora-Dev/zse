#include <metal_stdlib>
using namespace metal;

// A: current layout -- weights, scales, biases in three arrays.
kernel void split_layout(
    device const uint*  w  [[buffer(0)]],
    device const half*  sc [[buffer(1)]],
    device const half*  bi [[buffer(2)]],
    device const half*  x  [[buffer(3)]],
    device float*       out[[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& cols [[buffer(6)]],
    constant uint& grp  [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = gid.x;
    if (row >= rows) return;
    const uint wpr = cols >> 3, gpr = cols / grp, wpg = grp >> 3;
    device const uint* wr = w + (ulong)row * wpr;
    device const half* s  = sc + (ulong)row * gpr;
    device const half* b  = bi + (ulong)row * gpr;
    float acc = 0.0f;
    for (uint v = lane; v < wpr; v += 32) {
        const uint g = v / wpg;
        const float sv = float(s[g]), bv = float(b[g]);
        const uint word = wr[v];
        device const half4* x4 = (device const half4*)(x + (v << 3));
        const float4 xa = float4(x4[0]), xb = float4(x4[1]);
        float4 na, nb;
        na.x=float((word>>0)&0xF);  na.y=float((word>>4)&0xF);
        na.z=float((word>>8)&0xF);  na.w=float((word>>12)&0xF);
        nb.x=float((word>>16)&0xF); nb.y=float((word>>20)&0xF);
        nb.z=float((word>>24)&0xF); nb.w=float((word>>28)&0xF);
        const float sx = (xa.x+xa.y+xa.z+xa.w)+(xb.x+xb.y+xb.z+xb.w);
        acc += sv*(dot(na,xa)+dot(nb,xb)) + bv*sx;
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc;
}

// B: interleaved -- per group of 64: 8 packed words then scale+bias,
// contiguous, so the whole row is ONE read stream.
// Block layout per group: uint[8] weights, half scale, half bias,
// padded to 36 bytes -> use uint[9] (36 bytes) for alignment.
kernel void packed_layout(
    device const uint*  blk [[buffer(0)]],
    device const half*  x   [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& grp  [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = gid.x;
    if (row >= rows) return;
    const uint gpr = cols / grp;       // groups per row
    const uint wpg = grp >> 3;         // words per group (8 for grp=64)
    const uint uints_per_blk = wpg + 1;  // 8 weights + 1 uint holding s,b
    device const uint* br = blk + (ulong)row * gpr * uints_per_blk;
    float acc = 0.0f;
    for (uint g = lane; g < gpr; g += 32) {
        device const uint* blkp = br + (ulong)g * uints_per_blk;
        // scale and bias ride in the last uint of the block, so they
        // arrive in the same cache lines as the weights they scale.
        const uint sb = blkp[wpg];
        const half2 sbh = as_type<half2>(sb);
        const float sv = float(sbh.x), bv = float(sbh.y);
        for (uint j = 0; j < wpg; ++j) {
            const uint word = blkp[j];
            const uint v = g * wpg + j;
            device const half4* x4 = (device const half4*)(x + (v << 3));
            const float4 xa = float4(x4[0]), xb = float4(x4[1]);
            float4 na, nb;
            na.x=float((word>>0)&0xF);  na.y=float((word>>4)&0xF);
            na.z=float((word>>8)&0xF);  na.w=float((word>>12)&0xF);
            nb.x=float((word>>16)&0xF); nb.y=float((word>>20)&0xF);
            nb.z=float((word>>24)&0xF); nb.w=float((word>>28)&0xF);
            const float sx = (xa.x+xa.y+xa.z+xa.w)+(xb.x+xb.y+xb.z+xb.w);
            acc += sv*(dot(na,xa)+dot(nb,xb)) + bv*sx;
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc;
}
