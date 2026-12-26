// Q4_0 matrix times R vectors, for small R. Compiled once per variant with R, NR0 and NSG defined.
//
// Block (18 bytes): half d, then 16 bytes. Low half of byte j is weight j, high half is weight j + 16.
// weight = (code - 8) * d
#include <metal_stdlib>
using namespace metal;

struct Args { uint rows, cols; };

// Reads every weight and does almost nothing with it: the memory floor for this test.
kernel void touch(constant Args & a [[buffer(0)]], device const uint4 * w [[buffer(1)]],
                  device uint * out [[buffer(3)]],
                  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    const uint row_bytes = a.cols/32*18;
    const uint first = (tg*NSG + sg)*NR0*row_bytes/16, n = NR0*row_bytes/16;
    uint4 x = 0;
    for (uint i = lane; i < n; i += 32) x ^= w[first + i];
    const uint s = simd_xor(x.x ^ x.y ^ x.z ^ x.w);
    if (lane == 0) out[tg*NSG + sg] = s;
}

// The idea: unpack each weight once, then use it for R vectors.
// A SIMD group takes NR0 matrix rows. 4 lanes share a block (8 weights each), so it does 8 blocks a step.
kernel void rows(constant Args & a [[buffer(0)]], device const ushort * w [[buffer(1)]],
                 device const float * y [[buffer(2)]], device float * out [[buffer(3)]],
                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg*NSG + sg)*NR0;
    const uint blocks = a.cols/32, stride = blocks*9;          // in ushorts
    const ushort k = lane % 4;
    device const ushort * base = w + (ulong) r0*stride;

    float acc[NR0][R] = {};
    for (uint b = lane/4; b < blocks; b += 8) {
        // the 8 vector values this lane needs; .xzyw matches the order the bit tricks below produce
        float4 lo[R], hi[R];
        for (ushort r = 0; r < R; ++r) {
            device const float4 * v = (device const float4 *) (y + r*a.cols + b*32) + k;
            lo[r] = v[0].xzyw;
            hi[r] = v[4].xzyw*(1.0f/16);                       // high codes stay in place, as 16*code
        }
        for (ushort n = 0; n < NR0; ++n) {
            device const ushort * p = base + n*stride + b*9;
            const float d = as_type<half>(p[0]);
            const uint u = as_type<uint>(ushort2(p[1 + 2*k], p[2 + 2*k]));
            // OR-ing a small integer q into the bits of 1024.0h gives exactly 1024 + q, two at a time
            const uint2 e = uint2(u, u >> 8);
            const half4 wl = as_type<half4>((e & 0x000F000Fu) | 0x64006400u) - 1032.0h;   // code - 8
            const half4 wh = as_type<half4>((e & 0x00F000F0u) | 0x64006400u) - 1152.0h;   // 16*(code - 8)
            for (ushort r = 0; r < R; ++r) {
                acc[n][r] += d*(dot(float4(wl), lo[r]) + dot(float4(wh), hi[r]));
            }
        }
    }
    for (ushort n = 0; n < NR0; ++n) {
        for (ushort r = 0; r < R; ++r) {
            const float s = simd_sum(acc[n][r]);
            if (lane == 0) out[r*a.rows + r0 + n] = s;
        }
    }
}

// As `rows`, but 8 lanes share a block (4 weights each) and a step does 4 blocks.
// Half the vector values per lane, so more vectors fit in registers.
kernel void rows8(constant Args & a [[buffer(0)]], device const ushort * w [[buffer(1)]],
                  device const float * y [[buffer(2)]], device float * out [[buffer(3)]],
                  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg*NSG + sg)*NR0;
    const uint blocks = a.cols/32, stride = blocks*9;
    const ushort k = lane % 8;
    device const ushort * base = w + (ulong) r0*stride;

    float acc[NR0][R] = {};
    for (uint b = lane/8; b < blocks; b += 4) {
        float4 v[R];                                           // weights 2k, 2k+1 (low), 2k+16, 2k+17 (high)
        for (ushort r = 0; r < R; ++r) {
            device const float2 * p = (device const float2 *) (y + r*a.cols + b*32) + k;
            v[r] = float4(p[0], p[8]*(1.0f/16));
        }
        for (ushort n = 0; n < NR0; ++n) {
            device const ushort * p = base + n*stride + b*9;
            const float d = as_type<half>(p[0]);
            const uint q = p[1 + k];
            const uint s = (q & 0xFFu) | ((q & 0xFF00u) << 8); // one byte per 16-bit half
            const half4 c = as_type<half4>(uint2(s & 0x000F000Fu, s & 0x00F000F0u) | 0x64006400u) - half4(1032, 1032, 1152, 1152);
            for (ushort r = 0; r < R; ++r) acc[n][r] += d*dot(float4(c), v[r]);
        }
    }
    for (ushort n = 0; n < NR0; ++n) {
        for (ushort r = 0; r < R; ++r) {
            const float s = simd_sum(acc[n][r]);
            if (lane == 0) out[r*a.rows + r0 + n] = s;
        }
    }
}

// As `rows`, but the low and high halves of a block are done one after the other, so only half the
// vector values are live at once. Costs a second read of the same weights, which are then in cache.
kernel void split(constant Args & a [[buffer(0)]], device const ushort * w [[buffer(1)]],
                  device const float * y [[buffer(2)]], device float * out [[buffer(3)]],
                  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg*NSG + sg)*NR0;
    const uint blocks = a.cols/32, stride = blocks*9;
    const ushort k = lane % 4;
    device const ushort * base = w + (ulong) r0*stride;

    float acc[NR0][R] = {};
    for (uint b = lane/4; b < blocks; b += 8) {
        for (ushort half_ = 0; half_ < 2; ++half_) {
            float4 v[R];
            for (ushort r = 0; r < R; ++r) v[r] = ((device const float4 *) (y + r*a.cols + b*32 + half_*16))[k].xzyw;
            for (ushort n = 0; n < NR0; ++n) {
                device const ushort * p = base + n*stride + b*9;
                const float d = as_type<half>(p[0]);
                const uint u = as_type<uint>(ushort2(p[1 + 2*k], p[2 + 2*k])) >> (4*half_);
                const float4 c = d*float4(as_type<half4>((uint2(u, u >> 8) & 0x000F000Fu) | 0x64006400u) - 1032.0h);
                for (ushort r = 0; r < R; ++r) acc[n][r] += dot(c, v[r]);
            }
        }
    }
    for (ushort n = 0; n < NR0; ++n) {
        for (ushort r = 0; r < R; ++r) {
            const float s = simd_sum(acc[n][r]);
            if (lane == 0) out[r*a.rows + r0 + n] = s;
        }
    }
}

// Diagnostic only: `rows` with the vector rounded to 16-bit floats in registers. Loses precision.
kernel void halfy(constant Args & a [[buffer(0)]], device const ushort * w [[buffer(1)]],
                  device const float * y [[buffer(2)]], device float * out [[buffer(3)]],
                  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg*NSG + sg)*NR0;
    const uint blocks = a.cols/32, stride = blocks*9;
    const ushort k = lane % 4;
    device const ushort * base = w + (ulong) r0*stride;

    float acc[NR0][R] = {};
    for (uint b = lane/4; b < blocks; b += 8) {
        half4 lo[R], hi[R];
        for (ushort r = 0; r < R; ++r) {
            device const float4 * v = (device const float4 *) (y + r*a.cols + b*32) + k;
            lo[r] = half4(v[0].xzyw);
            hi[r] = half4(v[4].xzyw*(1.0f/16));
        }
        for (ushort n = 0; n < NR0; ++n) {
            device const ushort * p = base + n*stride + b*9;
            const float d = as_type<half>(p[0]);
            const uint u = as_type<uint>(ushort2(p[1 + 2*k], p[2 + 2*k]));
            const uint2 e = uint2(u, u >> 8);
            const half4 wl = as_type<half4>((e & 0x000F000Fu) | 0x64006400u) - 1032.0h;
            const half4 wh = as_type<half4>((e & 0x00F000F0u) | 0x64006400u) - 1152.0h;
            for (ushort r = 0; r < R; ++r) acc[n][r] += d*float(dot(wl, lo[r]) + dot(wh, hi[r]));
        }
    }
    for (ushort n = 0; n < NR0; ++n) {
        for (ushort r = 0; r < R; ++r) {
            const float s = simd_sum(acc[n][r]);
            if (lane == 0) out[r*a.rows + r0 + n] = s;
        }
    }
}
