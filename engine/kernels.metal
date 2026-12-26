// The kernels for one Gemma layer. Compiled once per shape, with R (vectors), H (head size)
// D (model width) and KV16 (1 stores the cache as 16-bit) defined.
//
// A threadgroup is a team of SIMD groups; a SIMD group is 32 lanes running in step.
// `simd_sum` adds one value from each lane.
#include <metal_stdlib>
using namespace metal;

// Keys and values are kept as 16-bit floats: attention spends its time reading them, so half the bytes
// is less waiting. They are safe to shorten because both are normalised, so they stay small.
#if KV16
typedef half4 KV;
#else
typedef float4 KV;
#endif

constant uint NR0 = 4, NSG = 4;          // `mul`: matrix rows per SIMD group, SIMD groups per threadgroup

// y = W x for R vectors. Q4_0 block (18 bytes): half d, then 16 bytes; the low half of byte j is
// weight j, the high half weight j + 16, and weight = (code - 8) * d.
// Reading weights is the slow part, so each is unpacked once and used for all R vectors.
// 4 lanes share a block (8 weights each), so a SIMD group does 8 blocks a step.
struct Mul { uint rows, cols; };
kernel void mul(constant Mul & a [[buffer(0)]], device const ushort * w [[buffer(1)]],
                device const float * x [[buffer(2)]], device float * out [[buffer(3)]],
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
            device const float4 * v = (device const float4 *) (x + r*a.cols + b*32) + k;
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
            for (ushort r = 0; r < R; ++r) acc[n][r] += d*(dot(float4(wl), lo[r]) + dot(float4(wh), hi[r]));
        }
    }
    for (ushort n = 0; n < NR0; ++n) {
        for (ushort r = 0; r < R; ++r) {
            const float s = simd_sum(acc[n][r]);
            if (lane == 0) out[r*a.rows + r0 + n] = s;
        }
    }
}

// Each kernel below waits for memory far more than it calculates, so neighbouring steps are merged:
// a merged kernel starts once and reads its vector once.

// RMSNorm: scale a vector to a root-mean-square of 1, then apply the learned gain per feature.
// One SIMD group per vector. Vector v goes to row (first + v) % slots, which can be a place in the cache.
// Positions such as `first` come from a buffer, so the CPU can write the commands before it knows them.
struct Norm { uint width; float eps; uint slots; };
template <typename T>
kernel void norm(constant Norm & a [[buffer(0)]], device const float4 * gain [[buffer(1)]],
                 device const float4 * x [[buffer(2)]], device T * out [[buffer(3)]],
                 constant uint & first [[buffer(5)]],
                 uint v [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint n = a.width/4;
    device const float4 * from = x + v*n;
    device T * to = out + (first + v) % a.slots*n;
    float s = 0;
    for (uint i = lane; i < n; i += 32) s += dot(from[i], from[i]);
    const float scale = rsqrt(simd_sum(s)/a.width + a.eps);
    for (uint i = lane; i < n; i += 32) to[i] = T(from[i]*scale*gain[i]);
}
template [[host_name("norm")]]       kernel decltype(norm<float4>) norm<float4>;
#if KV16
template [[host_name("norm_store")]] kernel decltype(norm<half4>) norm<half4>;
#endif

// RMSNorm, then RoPE: turn each pair (j, j + H/2) by an angle set by the token's position.
// The CPU prepares one row per token: H/2 cosines, then H/2 sines.
struct Turn { uint heads; float eps; uint slots; };
template <typename T>
kernel void norm_turn(constant Turn & a [[buffer(0)]], device const float4 * gain [[buffer(1)]],
                      device const float4 * x [[buffer(2)]], device T * out [[buffer(3)]],
                      device const float4 * turn [[buffer(4)]], constant uint & first [[buffer(5)]],
                      uint v [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint n = H/4, half_ = H/8;
    device const float4 * from = x + v*n, * t = turn + v/a.heads*n;
    device T * to = out + (first + v) % a.slots*n;
    float s = 0;
    for (uint i = lane; i < half_; i += 32) s += dot(from[i], from[i]) + dot(from[i + half_], from[i + half_]);
    const float scale = rsqrt(simd_sum(s)/H + a.eps);
    for (uint i = lane; i < half_; i += 32) {
        const float4 x0 = from[i]*scale*gain[i], x1 = from[i + half_]*scale*gain[i + half_];
        const float4 cosine = t[i], sine = t[i + half_];
        to[i] = T(x0*cosine - x1*sine);
        to[i + half_] = T(x0*sine + x1*cosine);
    }
}
template [[host_name("norm_turn")]]       kernel decltype(norm_turn<float4>) norm_turn<float4>;
#if KV16
template [[host_name("norm_turn_store")]] kernel decltype(norm_turn<half4>) norm_turn<half4>;
#endif

// The end of a block and the start of the next:  x = (x + norm(h)) * scale,  then  h = norm(x).
struct Residual { float eps, scale; uint more; };              // more = 0 leaves out the second part
kernel void residual(constant Residual & a [[buffer(0)]], device const float4 * gain [[buffer(1)]],
                     device float4 * h [[buffer(2)]], device float4 * x [[buffer(3)]],
                     device const float4 * next_gain [[buffer(4)]],
                     uint v [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint n = D/4, L = D/128;                         // float4s per vector, and per lane
    device float4 * hv = h + v*n + lane, * xv = x + v*n + lane;
    float4 y[L];
    float s = 0;
    for (uint l = 0; l < L; ++l) { y[l] = hv[l*32]; s += dot(y[l], y[l]); }
    float scale = rsqrt(simd_sum(s)/D + a.eps);
    s = 0;
    for (uint l = 0; l < L; ++l) {
        y[l] = (xv[l*32] + y[l]*scale*gain[l*32 + lane])*a.scale;
        xv[l*32] = y[l];
        s += dot(y[l], y[l]);
    }
    if (!a.more) return;
    scale = rsqrt(simd_sum(s)/D + a.eps);
    for (uint l = 0; l < L; ++l) hv[l*32] = y[l]*scale*next_gain[l*32 + lane];
}

// Attention for one query head: the average of the values, weighted by softmax(query . key).
// Walks back from the query's own position by age, up to the window, so no mask is needed.
// skip = 1 leaves out the query's own position: the drafter runs before the main model has stored it.
//
// Softmax divides e^score by the sum of all e^score. To avoid overflow, everything is kept relative
// to the largest score so far; when a larger one turns up, the partial sums are scaled down to match.
// That needs one sweep and stores no scores. 8 SIMD groups take every 8th key each, then combine.
struct Attend { uint window, slots, heads, skip; };
constant uint TEAM = 8;
kernel void attend(constant Attend & a [[buffer(0)]], device const float4 * q [[buffer(2)]],
                   device const KV * keys [[buffer(3)]], device const KV * values [[buffer(4)]],
                   device float4 * out [[buffer(5)]], constant uint & first [[buffer(6)]],
                   uint id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint n = H/4, L = H/128;                         // float4s per vector, and per lane
    threadgroup float4 parts[TEAM][n];
    threadgroup float2 tops[TEAM];                             // largest score, sum of e^(score - largest)

    const uint pos = first + id/a.heads, count = min(pos + 1, a.window);
    float4 query[L], acc[L];
    for (uint l = 0; l < L; ++l) { query[l] = q[id*n + l*32 + lane]; acc[l] = 0; }
    float top = -1e9f, sum = 0;
    for (uint age = sg + a.skip; age < count; age += TEAM) {
        const uint slot = (pos - age) % a.slots*n;
        float s = 0;
        for (uint l = 0; l < L; ++l) s += dot(query[l], float4(keys[slot + l*32 + lane]));
        s = simd_sum(s);
        const float higher = max(top, s), shrink = exp(top - higher), e = exp(s - higher);
        for (uint l = 0; l < L; ++l) acc[l] = acc[l]*shrink + e*float4(values[slot + l*32 + lane]);
        sum = sum*shrink + e;
        top = higher;
    }
    for (uint l = 0; l < L; ++l) parts[sg][l*32 + lane] = acc[l];
    if (lane == 0) tops[sg] = float2(top, sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint i = sg*32 + lane;                               // each thread finishes one float4
    if (i >= n) return;
    float best = tops[0].x, total = 0;
    for (uint s = 1; s < TEAM; ++s) best = max(best, tops[s].x);
    float4 mixed = 0;
    for (uint s = 0; s < TEAM; ++s) {
        const float e = exp(tops[s].x - best);
        mixed += e*parts[s][i];
        total += e*tops[s].y;
    }
    out[id*n + i] = mixed/total;
}

// out = gelu(a) * b. GELU is about 0 for negative a and about a for positive a.
// Used by the MLP and by the per-layer input; b_stride steps from one token's b to the next.
struct Gate { uint width, b_stride; };
kernel void gate(constant Gate & g [[buffer(0)]], device const float4 * a [[buffer(2)]],
                 device const float4 * b [[buffer(3)]], device float4 * out [[buffer(4)]],
                 uint id [[thread_position_in_grid]]) {
    const uint n = g.width/4;
    const float4 x = a[id];
    // tanh is 1 to float precision beyond 9, and the fast version overflows for large inputs
    const float4 t = tanh(clamp(0.7978845608f*(x + 0.044715f*x*x*x), -15.0f, 15.0f));
    out[id] = 0.5f*x*(1 + t)*b[id/n*(g.b_stride/4) + id % n];
}

// out = (a + b) * scale
kernel void add(constant float & scale [[buffer(0)]], device const float4 * a [[buffer(2)]],
                device const float4 * b [[buffer(3)]], device float4 * out [[buffer(4)]],
                uint id [[thread_position_in_grid]]) {
    out[id] = (a[id] + b[id])*scale;
}

kernel void copy(device const float4 * from [[buffer(0)]], device float4 * to [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    to[i] = from[i];
}

// Attention for all 8 query heads of one token at once, for reading prompts. The heads look at the same keys, so
// they make up one side of an 8x8 matrix multiply. The keys go by in portions of 256, oldest first:
//   1. each SIMD group scores a share of the keys against the 8 heads;
//   2. each SIMD group turns one head's scores into e^(score - largest so far), as in `attend`;
//   3. each SIMD group adds up a share of the value columns, weighted by those.
constant uint PORTION = 256;
inline uint lane_row(uint l) { return (l/4 & 4) + l/2 % 4; }   // see mul_tiles
inline uint lane_col(uint l) { return (l/4 & 2)*2 + l % 2*2; }
#if KV16
typedef half KV1; typedef half2 KV2; typedef simdgroup_half8x8 KV8x8;
#else
typedef float KV1; typedef float2 KV2; typedef simdgroup_float8x8 KV8x8;
#endif
kernel void attend_many(constant Attend & a [[buffer(0)]], device const float * q [[buffer(2)]],
                        device const KV1 * keys [[buffer(3)]], device const KV1 * values [[buffer(4)]],
                        device float * out [[buffer(5)]], constant uint & first [[buffer(6)]],
                        uint id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    constexpr ushort KEYS = PORTION/64, COLS = H/64;           // 8x8 tiles per SIMD group: of keys, of value columns
    threadgroup float scores[8][PORTION];
    threadgroup float shrink[8], totals[8];
    const uint m = lane_row(lane), c = lane_col(lane);
    const uint pos = first + id, count = min(pos + 1, a.window), oldest = pos + 1 - count;
    device const float * mine = q + (id*8 + m)*H + c;          // this lane's head and first column
    float top = -1e9f, sum = 0;
    float2 acc[COLS] = {};

    for (uint from = 0; from < count; from += PORTION) {
        // 1. scores: heads x keys
        device const KV1 * k0[KEYS], * k1[KEYS];
        simdgroup_float8x8 s[KEYS];
        for (ushort t = 0; t < KEYS; ++t) {
            const uint key = from + (sg*KEYS + t)*8 + c;
            k0[t] = keys + (oldest + min(key, count - 1)) % a.slots*H + m;
            k1[t] = keys + (oldest + min(key + 1, count - 1)) % a.slots*H + m;
            s[t] = simdgroup_float8x8(0);
        }
        for (uint i = 0; i < H; i += 8) {
            simdgroup_float8x8 query;
            query.thread_elements()[0] = mine[i];
            query.thread_elements()[1] = mine[i + 1];
            for (ushort t = 0; t < KEYS; ++t) {
                KV8x8 key;
                key.thread_elements()[0] = k0[t][i];
                key.thread_elements()[1] = k1[t][i];
                simdgroup_multiply_accumulate(s[t], query, key, s[t]);
            }
        }
        for (ushort t = 0; t < KEYS; ++t) {
            const uint at = (sg*KEYS + t)*8 + c;
            for (ushort e = 0; e < 2; ++e) scores[m][at + e] = from + at + e < count ? s[t].thread_elements()[e] : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. weights, for head number sg
        float best = -INFINITY;
        for (uint i = lane; i < PORTION; i += 32) best = max(best, scores[sg][i]);
        const float higher = max(top, simd_max(best)), less = exp(top - higher);
        float added = 0;
        for (uint i = lane; i < PORTION; i += 32) added += scores[sg][i] = exp(scores[sg][i] - higher);
        sum = sum*less + simd_sum(added);
        top = higher;
        if (lane == 0) { shrink[sg] = less; totals[sg] = sum; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. the weighted sum of the values, for H/8 of the columns
        simdgroup_float8x8 total[COLS];
        for (ushort t = 0; t < COLS; ++t) {
            total[t].thread_elements()[0] = acc[t].x*shrink[m];
            total[t].thread_elements()[1] = acc[t].y*shrink[m];
        }
        for (uint i = 0; i < PORTION && from + i < count; i += 8) {
            simdgroup_float8x8 weight;
            simdgroup_load(weight, &scores[0][i], PORTION);
            device const KV1 * v = values + (oldest + min(from + i + m, count - 1)) % a.slots*H + sg*COLS*8 + c;
            for (ushort t = 0; t < COLS; ++t) {
                const KV2 y = *(device const KV2 *) (v + t*8);
                KV8x8 value;
                value.thread_elements()[0] = y.x;
                value.thread_elements()[1] = y.y;
                simdgroup_multiply_accumulate(total[t], weight, value, total[t]);
            }
        }
        for (ushort t = 0; t < COLS; ++t) acc[t] = float2(total[t].thread_elements()[0], total[t].thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (ushort t = 0; t < COLS; ++t) *(device float2 *) (out + (id*8 + m)*H + sg*COLS*8 + t*8 + c) = acc[t]/totals[m];
}

// y = W x for 4 to 8 vectors. `mul` runs out of registers there, so this one uses the GPU's 8x8 matrix
// multiply. That always does 8 vectors: with fewer, the rest is computed and thrown away, so x must
// have 8 rows of memory behind it. The method is from llama.cpp's kernel_mul_mv_mma (MIT licence).
//
// Each lane holds 2 neighbouring elements of an 8x8 matrix: row `m`, columns `c` and `c + 1`. Knowing that,
// a lane can unpack its own 2 elements straight into the matrix, without a detour through shared memory.
// (lane_row and lane_col say which.)
// A threadgroup does 16 matrix rows (2 tiles); its 4 SIMD groups take every 4th block of them.
struct MulTiles { uint rows, cols, used; };
kernel void mul_tiles(constant MulTiles & a [[buffer(0)]], device const ushort * w [[buffer(1)]],
                      device const float * x [[buffer(2)]], device float * out [[buffer(3)]],
                      threadgroup float * parts [[threadgroup(0)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint m = lane_row(lane), c = lane_col(lane), blocks = a.cols/32;
    device const ushort * p[2];                                // this lane's row in each tile
    for (ushort t = 0; t < 2; ++t) p[t] = w + (ulong) (tg*16 + t*8 + m)*blocks*9;
    device const float2 * v[2] = {(device const float2 *) (x + c*a.cols) + m, (device const float2 *) (x + (c + 1)*a.cols) + m};

    // Fetch the next block while working on this one, so that the wait for memory overlaps the arithmetic.
    float2 sum[2] = {}, next_lo[2], next_hi[2];
    ushort2 next_q[2];
    float next_d[2];
    for (uint b = sg; b < blocks + 4; b += 4) {
        ushort2 q[2];
        float d[2];
        float2 lo[2], hi[2];
        for (ushort t = 0; t < 2; ++t) {
            q[t] = next_q[t]; d[t] = next_d[t]; lo[t] = next_lo[t]; hi[t] = next_hi[t]*(1.0f/16);
        }
        const uint n = min(b, blocks - 1);
        for (ushort t = 0; t < 2; ++t) {
            device const ushort * block = p[t] + n*9;
            next_d[t] = as_type<half>(block[0]);
            next_q[t] = ushort2(block[1 + c], block[2 + c]);
            next_lo[t] = v[t][n*16];                           // here t counts vectors c and c + 1
            next_hi[t] = v[t][n*16 + 8];
        }
        if (b == sg) continue;                                 // nothing to work on yet

        // Four steps: the low and high half of the even bytes, then of the odd bytes
        simdgroup_float8x8 part[2] = {simdgroup_float8x8(0), simdgroup_float8x8(0)};
        for (ushort s = 0; s < 4; ++s) {
            const bool high = s % 2, odd = s/2;
            simdgroup_float8x8 vectors;
            for (ushort e = 0; e < 2; ++e) {
                const float2 y = high ? hi[e] : lo[e];
                vectors.thread_elements()[e] = odd ? y.y : y.x;
            }
            for (ushort t = 0; t < 2; ++t) {
                const ushort2 code = odd ? q[t] >> 8 : q[t];   // high codes stay in place, as 16*code
                const half2 weight = high ? as_type<half2>(ushort2((code & 0xF0) | 0x6400)) - 1152.0h
                                          : as_type<half2>(ushort2((code & 0x0F) | 0x6400)) - 1032.0h;
                simdgroup_half8x8 weights;
                weights.thread_elements()[0] = weight.x;
                weights.thread_elements()[1] = weight.y;
                simdgroup_multiply_accumulate(part[t], weights, vectors, part[t]);
            }
        }
        for (ushort t = 0; t < 2; ++t) sum[t] += d[t]*float2(part[t].thread_elements()[0], part[t].thread_elements()[1]);
    }

    threadgroup float2 * mine = (threadgroup float2 *) parts + sg*64;
    for (ushort t = 0; t < 2; ++t) mine[t*32 + lane] = sum[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 1) return;
    float2 total = 0;
    for (ushort g = 0; g < 4; ++g) total += ((threadgroup float2 *) parts)[g*64 + sg*32 + lane];
    for (ushort e = 0; e < 2; ++e) if (c + e < a.used) out[(c + e)*a.rows + tg*16 + sg*8 + m] = total[e];
}

// y = W x for 9 to 32 vectors, for reading prompts. As `mul_tiles`, but with 4 tiles of 8 vectors for each
// tile of weights: 32 vectors share one read. It does not fetch ahead, because here the arithmetic takes
// longer than the reading. With fewer than 32 vectors the last one is repeated and the extra results dropped.
constant ushort HIGH = 2, WIDE = 4;              // tiles of matrix rows, tiles of vectors
kernel void mul_many(constant MulTiles & a [[buffer(0)]], device const ushort * w [[buffer(1)]],
                     device const float * x [[buffer(2)]], device float * out [[buffer(3)]],
                     threadgroup float2 * parts [[threadgroup(0)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint m = lane_row(lane), c = lane_col(lane), blocks = a.cols/32;
    device const ushort * p[HIGH];
    for (ushort t = 0; t < HIGH; ++t) p[t] = w + (ulong) ((tg*HIGH + t)*8 + m)*blocks*9;
    device const float2 * v[WIDE][2];
    for (ushort r = 0; r < WIDE; ++r)
        for (ushort e = 0; e < 2; ++e) v[r][e] = (device const float2 *) (x + min(r*8 + c + e, a.used - 1)*a.cols) + m;

    float2 sum[WIDE][HIGH] = {};
    for (uint b = sg; b < blocks; b += 4) {
        ushort2 q[HIGH];
        float d[HIGH];
        float2 lo[WIDE][2], hi[WIDE][2];
        for (ushort t = 0; t < HIGH; ++t) {
            device const ushort * block = p[t] + b*9;
            d[t] = as_type<half>(block[0]);
            q[t] = ushort2(block[1 + c], block[2 + c]);
        }
        for (ushort r = 0; r < WIDE; ++r) {
            for (ushort e = 0; e < 2; ++e) {
                lo[r][e] = v[r][e][b*16];
                hi[r][e] = v[r][e][b*16 + 8]*(1.0f/16);
            }
        }
        simdgroup_float8x8 part[WIDE][HIGH];
        for (ushort r = 0; r < WIDE; ++r) for (ushort t = 0; t < HIGH; ++t) part[r][t] = simdgroup_float8x8(0);
        #pragma clang loop unroll(full)
        for (ushort s = 0; s < 4; ++s) {
            const bool high = s % 2, odd = s/2;
            simdgroup_float8x8 vectors[WIDE];
            #pragma clang loop unroll(full)
            for (ushort r = 0; r < WIDE; ++r) {
                for (ushort e = 0; e < 2; ++e) {
                    const float2 y = high ? hi[r][e] : lo[r][e];
                    vectors[r].thread_elements()[e] = odd ? y.y : y.x;
                }
            }
            #pragma clang loop unroll(full)
            for (ushort t = 0; t < HIGH; ++t) {
                const ushort2 code = odd ? q[t] >> 8 : q[t];
                const half2 weight = high ? as_type<half2>(ushort2((code & 0xF0) | 0x6400)) - 1152.0h
                                          : as_type<half2>(ushort2((code & 0x0F) | 0x6400)) - 1032.0h;
                simdgroup_half8x8 weights;
                weights.thread_elements()[0] = weight.x;
                weights.thread_elements()[1] = weight.y;
                #pragma clang loop unroll(full)
                for (ushort r = 0; r < WIDE; ++r) simdgroup_multiply_accumulate(part[r][t], weights, vectors[r], part[r][t]);
            }
        }
        for (ushort r = 0; r < WIDE; ++r)
            for (ushort t = 0; t < HIGH; ++t) sum[r][t] += d[t]*float2(part[r][t].thread_elements()[0], part[r][t].thread_elements()[1]);
    }

    for (ushort r = 0; r < WIDE; ++r) for (ushort t = 0; t < HIGH; ++t) parts[((sg*WIDE + r)*HIGH + t)*32 + lane] = sum[r][t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint tile = sg; tile < WIDE*HIGH; tile += 4) {        // each SIMD group adds up 2 of the 8 tiles
        float2 total = 0;
        for (uint g = 0; g < 4; ++g) total += parts[(g*WIDE*HIGH + tile)*32 + lane];
        const uint r = tile/HIGH*8 + c, row = (tg*HIGH + tile % HIGH)*8 + m;
        for (ushort e = 0; e < 2; ++e) if (r + e < a.used) out[(r + e)*a.rows + row] = total[e];
    }
}

// ---- for drafting ----

// One row of a Q4_0 table, scaled: a token's embedding. The token number comes from the GPU itself.
struct Lookup { uint cols; float scale; };
kernel void lookup(constant Lookup & a [[buffer(0)]], device const ushort * table [[buffer(1)]],
                   device const uint & token [[buffer(2)]], device float * out [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    device const ushort * p = table + token*(a.cols/32*9) + i/32*9;
    const uint j = i % 32, byte = (p[1 + j % 16/2] >> (j % 2*8)) & 255, code = j < 16 ? byte & 15 : byte >> 4;
    out[i] = (float(code) - 8)*as_type<half>(p[0])*a.scale;
}

// Which of 262144 scores is largest? `pick` finds the best of each 4096, `pick_best` the best of those.
// Equal scores go to the lower token number.
kernel void pick(device const float4 * scores [[buffer(2)]], device uint2 * best [[buffer(3)]],
                 uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float top = -INFINITY;
    uint at = 0;
    for (uint i = g*1024 + lane; i < (g + 1)*1024; i += 32) {
        const float4 s = scores[i];
        for (uint j = 0; j < 4; ++j) if (s[j] > top) { top = s[j]; at = i*4 + j; }
    }
    const float m = simd_max(top);
    at = simd_min(top == m ? at : UINT_MAX);
    if (lane == 0) best[g] = uint2(as_type<uint>(m), at);
}
kernel void pick_best(device const uint2 * best [[buffer(2)]], device uint & token [[buffer(3)]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const float s0 = as_type<float>(best[lane].x), s1 = as_type<float>(best[lane + 32].x);
    const float top = max(s0, s1), m = simd_max(top);
    const uint at = simd_min(top == m ? (s0 == m ? best[lane].y : best[lane + 32].y) : UINT_MAX);
    if (lane == 0) token = at;
}
