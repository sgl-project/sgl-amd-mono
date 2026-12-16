// SPDX-License-Identifier: Apache-2.0
// Muse Spark MoE finalize fused with TP8 column-split all-reduce (gfx950, xGMI peers, NR = 8).
//
// Every token row r (hidden 4096, top-8) is split into 8 contiguous 512-BF16 (1 KiB = 64 uint4 packs = 1 wave64)
// column slices s in {0..7}, statically owned by rank s. Every row exercises all 7 xGMI links concurrently in both
// stages, across every M in 1..max_rows (1024), eliminating row-owner wave imbalance and closing the M=16..127 gap.
//
// Kernel: muse_tp8_2s_coop512 (grid = M, block = 512 = 8 waves):
//   - Finalize on threads 0..255 (2-slot batched exact FlyDSL muse_moe_finalize_vector_flydsl numerics -> rowbuf[4096])
//   - Each wave sends one slice to its owner and puts that peer's contribution to our slice into LDS.
//   - All waves add the same eight packs in rank order. Each returns the result on its own link and
//     writes the corresponding remote slice. Wave 0 supplies the local result without a peer transfer.
//
// Bitwise identical to FlyDSL muse_moe_finalize_vector_flydsl + FP32 rank-order 0..7 sum, up to -0.0 -> +0.0.
#include <hip/hip_runtime.h>
#include <cstdint>

#ifndef NR
#define NR 8
#endif
#define HID 4096
#define TOPK 8
#define SLICE_BYTES 1024
#define PACKS_PER_SLICE 64
#define PACKS_PER_ROW 512
#define SENT2 0x80008000u

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef __amdgpu_buffer_rsrc_t rsrc_t;
#define CPOL_SYS 17
#define CPOL_SYS_VOL (17 | (1u << 31))

#ifndef MUSE_SQRT
#define MUSE_SQRT __builtin_amdgcn_sqrtf
#endif

struct Peers8 {
    uint8_t* inbox[8];
};

struct Tp8ColsArgs {
    const uint16_t* y;       // [M * 8, 4096] bf16 per-slot expert rows
    const uint16_t* gamma;   // [4096] bf16 post-expert norm weight
    const float* scores;     // [M, 8]
    const int32_t* ids;      // [M, 8] global expert ids
    uint2* out;              // [M, 4096] FP8 E4M3
    float* scales;
    Peers8 peers;            // 8 peer inbox bases
    int32_t* slice_state;    // [max_rows]: call count per row
    int32_t local_start;
    int32_t num_local;
    float eps;
    float gain;
    int32_t rank;
    int32_t rows;
    uint32_t max_rows;
    uint32_t _pad;
    uint64_t deadline_ticks;
};
static_assert(sizeof(Tp8ColsArgs) == 160, "Tp8ColsArgs is mirrored by a ctypes struct");

__device__ __forceinline__ rsrc_t make_rsrc(const void* base) {
    return __builtin_amdgcn_make_buffer_rsrc((void*)base, 0, 0x7fffffff, 0x00020000);
}
__device__ __forceinline__ void bst_x4(rsrc_t r, uint32_t off, uint4 v) {
    u32x4 t = {v.x, v.y, v.z, v.w};
    __builtin_amdgcn_raw_buffer_store_b128(t, r, off, 0, CPOL_SYS);
}
__device__ __forceinline__ uint4 bld_x4(rsrc_t r, uint32_t off) {
    u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(r, off, 0, CPOL_SYS_VOL);
    asm volatile("" ::: "memory");
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void wg_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// The last cache line of each inbox is a sticky failure flag, initialized
// with the same sentinel as the data. Read the 100 MHz clock only on a stall.
__device__ __forceinline__ void check_wait(const Tp8ColsArgs& a, rsrc_t my,
                                           uint32_t& polls, uint64_t& start) {
    if ((++polls & 255u) != 0) return;
    const uint32_t flag = 48u * a.max_rows * SLICE_BYTES;
    const uint64_t now = __builtin_amdgcn_s_memrealtime();
    if (start == 0) start = now;
    if (bld_x4(my, flag).x != SENT2) __builtin_trap();
    if (now - start > a.deadline_ticks) {
        for (int p = 0; p < 8; ++p)
            bst_x4(make_rsrc(a.peers.inbox[p]), flag, make_uint4(1, 1, 1, 1));
        __threadfence_system();
        __builtin_trap();
    }
}

#include "post_qkv.h"

__device__ __forceinline__ uint32_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ uint32_t no_neg_zero(uint32_t b16) { return b16 == 0x8000u ? 0u : b16; }

// Round both products before the norm. Only canonicalize zero for the
// peer packets, where negative zero denotes an unwritten half-word.
__device__ __forceinline__ uint32_t pack_pair(float lo, float hi) {
    uint32_t result;
    asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(result) : "v"(lo), "v"(hi));
    return result;
}
__device__ __forceinline__ uint32_t packet_pair(float lo, float hi) {
    const uint32_t b = pack_pair(lo, hi);
    return no_neg_zero(b & 0xffffu) | (no_neg_zero(b >> 16) << 16);
}
__device__ __forceinline__ uint32_t mul_pair(uint32_t a, uint32_t b) {
    return pack_pair(bf2f(a) * bf2f(b), bf2f(a >> 16) * bf2f(b >> 16));
}

__device__ __forceinline__ uint32_t sent_mask(uint32_t x) {
    const uint32_t y = x ^ SENT2;
    return (y - 0x00010001u) & ~y & SENT2;
}
__device__ __forceinline__ bool has_sentinel(uint4 v) {
    return (sent_mask(v.x) | sent_mask(v.y) | sent_mask(v.z) | sent_mask(v.w)) != 0u;
}

__device__ __forceinline__ void add_pack(uint4 v, float* acc, bool first) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float lo = bf2f(w[i] & 0xffffu), hi = bf2f(w[i] >> 16);
        acc[2 * i] = first ? lo : acc[2 * i] + lo;
        acc[2 * i + 1] = first ? hi : acc[2 * i + 1] + hi;
    }
}
__device__ __forceinline__ uint4 pack_acc(const float* acc) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = packet_pair(acc[2 * i], acc[2 * i + 1]);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}
__device__ __forceinline__ uint4 reduce_rank_order_8(const uint4 vals[8]) {
    float acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) add_pack(vals[r], acc, r == 0);
    return pack_acc(acc);
}

// Inbox layout (per rank): 48 * max_rows * 1024 B (48 MiB at max_rows = 1024).
//   Stage 1: [slot 0..2][sender 0..7][row 0..max_rows-1][1024 B]
//   Stage 2: [slot 0..2][owner  0..7][row 0..max_rows-1][1024 B]
__device__ __forceinline__ uint32_t s1_off(const Tp8ColsArgs& a, uint32_t slot, int sender, int r) {
    return ((slot * 8u + (uint32_t)sender) * a.max_rows + (uint32_t)r) * SLICE_BYTES;
}
__device__ __forceinline__ uint32_t s2_off(const Tp8ColsArgs& a, uint32_t slot, int owner, int r) {
    return ((24u + slot * 8u + (uint32_t)owner) * a.max_rows + (uint32_t)r) * SLICE_BYTES;
}

__device__ __forceinline__ uint2 load_gamma_scaled_bf(const uint16_t* gamma, int off, float gain) {
    const uint2 g = *(const uint2*)(gamma + off);
    if (gain == 0.f) return g;
    const uint32_t s0 = f2bf(bf2f(g.x & 0xffffu) + gain);
    const uint32_t s1 = f2bf(bf2f(g.x >> 16) + gain);
    const uint32_t s2 = f2bf(bf2f(g.y & 0xffffu) + gain);
    const uint32_t s3 = f2bf(bf2f(g.y >> 16) + gain);
    return make_uint2(s0 | (s1 << 16), s2 | (s3 << 16));
}
__device__ __forceinline__ uint2 mul_bf_and_sq(uint2 raw, uint2 scl_bf, float& ss) {
    const uint2 val = make_uint2(mul_pair(raw.x, scl_bf.x), mul_pair(raw.y, scl_bf.y));
    const float v0 = bf2f(val.x), v1 = bf2f(val.x >> 16);
    const float v2 = bf2f(val.y), v3 = bf2f(val.y >> 16);
    ss = ss + v0 * v0;
    ss = ss + v1 * v1;
    ss = ss + v2 * v2;
    ss = ss + v3 * v3;
    return val;
}
__device__ __forceinline__ void fma_bf_chunk(uint2 vbf, float sc, float* st4) {
    st4[0] = st4[0] + sc * bf2f(vbf.x & 0xffffu);
    st4[1] = st4[1] + sc * bf2f(vbf.x >> 16);
    st4[2] = st4[2] + sc * bf2f(vbf.y & 0xffffu);
    st4[3] = st4[3] + sc * bf2f(vbf.y >> 16);
}
__device__ __forceinline__ uint2 pack_st4(const float* st4) {
    return make_uint2(packet_pair(st4[0], st4[1]), packet_pair(st4[2], st4[3]));
}
__device__ __forceinline__ float wave_reduce_sum(float ss) {
#pragma unroll
    for (int sh = 32; sh >= 1; sh >>= 1) ss = ss + __shfl_xor(ss, sh, 64);
    return ss;
}

__device__ __forceinline__ bool finalize_row_full_512(
    const Tp8ColsArgs& a,
    int r,
    int tid,
    int lane,
    int wave,
    float* sums,
    uint16_t* rowbuf
) {
    const int row_slot0 = r * TOPK;
    uint32_t loc_mask = 0u;
#pragma unroll
    for (int s = 0; s < TOPK; ++s) {
        const int e = a.ids[row_slot0 + s];
        if (e >= a.local_start && e < a.local_start + a.num_local) loc_mask |= (1u << s);
    }
    if (loc_mask == 0u) return false;

    uint2 scl_bf[4];
    float st[16];
    if (tid < 256) {
#pragma unroll
        for (int c = 0; c < 4; ++c) scl_bf[c] = load_gamma_scaled_bf(a.gamma, tid * 4 + c * 1024, a.gain);
#pragma unroll
        for (int k = 0; k < 16; ++k) st[k] = 0.f;
    }

    int k = 0;
    while (loc_mask != 0u) {
        const int s0 = __ffs(loc_mask) - 1;
        loc_mask &= loc_mask - 1u;
        if (loc_mask != 0u) {
            const int s1 = __ffs(loc_mask) - 1;
            loc_mask &= loc_mask - 1u;
            uint2 r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3;
            if (tid < 256) {
                const uint16_t* y0 = a.y + (size_t)(row_slot0 + s0) * HID + tid * 4;
                const uint16_t* y1 = a.y + (size_t)(row_slot0 + s1) * HID + tid * 4;
                r0_0 = *(const uint2*)(y0 + 0 * 1024); r0_1 = *(const uint2*)(y0 + 1 * 1024);
                r0_2 = *(const uint2*)(y0 + 2 * 1024); r0_3 = *(const uint2*)(y0 + 3 * 1024);
                r1_0 = *(const uint2*)(y1 + 0 * 1024); r1_1 = *(const uint2*)(y1 + 1 * 1024);
                r1_2 = *(const uint2*)(y1 + 2 * 1024); r1_3 = *(const uint2*)(y1 + 3 * 1024);
                float ss0 = 0.f, ss1 = 0.f;
                r0_0 = mul_bf_and_sq(r0_0, scl_bf[0], ss0); r0_1 = mul_bf_and_sq(r0_1, scl_bf[1], ss0);
                r0_2 = mul_bf_and_sq(r0_2, scl_bf[2], ss0); r0_3 = mul_bf_and_sq(r0_3, scl_bf[3], ss0);
                r1_0 = mul_bf_and_sq(r1_0, scl_bf[0], ss1); r1_1 = mul_bf_and_sq(r1_1, scl_bf[1], ss1);
                r1_2 = mul_bf_and_sq(r1_2, scl_bf[2], ss1); r1_3 = mul_bf_and_sq(r1_3, scl_bf[3], ss1);
                ss0 = wave_reduce_sum(ss0); ss1 = wave_reduce_sum(ss1);
                if (lane == 0) { sums[k * 4 + wave] = ss0; sums[(k + 1) * 4 + wave] = ss1; }
            }
            __syncthreads();
            if (tid < 256) {
                float t0 = 0.f, t1 = 0.f;
#pragma unroll
                for (int w = 0; w < 4; ++w) { t0 = t0 + sums[k * 4 + w]; t1 = t1 + sums[(k + 1) * 4 + w]; }
                const float sc0 = a.scores[row_slot0 + s0] * (1.0f / MUSE_SQRT(t0 * (1.0f / HID) + a.eps));
                const float sc1 = a.scores[row_slot0 + s1] * (1.0f / MUSE_SQRT(t1 * (1.0f / HID) + a.eps));
                fma_bf_chunk(r0_0, sc0, st + 0);  fma_bf_chunk(r1_0, sc1, st + 0);
                fma_bf_chunk(r0_1, sc0, st + 4);  fma_bf_chunk(r1_1, sc1, st + 4);
                fma_bf_chunk(r0_2, sc0, st + 8);  fma_bf_chunk(r1_2, sc1, st + 8);
                fma_bf_chunk(r0_3, sc0, st + 12); fma_bf_chunk(r1_3, sc1, st + 12);
            }
            k += 2;
            continue;
        }
        uint2 r0, r1, r2, r3;
        if (tid < 256) {
            const uint16_t* y0 = a.y + (size_t)(row_slot0 + s0) * HID + tid * 4;
            r0 = *(const uint2*)(y0 + 0 * 1024); r1 = *(const uint2*)(y0 + 1 * 1024);
            r2 = *(const uint2*)(y0 + 2 * 1024); r3 = *(const uint2*)(y0 + 3 * 1024);
            float ss = 0.f;
            r0 = mul_bf_and_sq(r0, scl_bf[0], ss); r1 = mul_bf_and_sq(r1, scl_bf[1], ss);
            r2 = mul_bf_and_sq(r2, scl_bf[2], ss); r3 = mul_bf_and_sq(r3, scl_bf[3], ss);
            ss = wave_reduce_sum(ss);
            if (lane == 0) sums[k * 4 + wave] = ss;
        }
        __syncthreads();
        if (tid < 256) {
            float total = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) total = total + sums[k * 4 + w];
            const float sc = a.scores[row_slot0 + s0] * (1.0f / MUSE_SQRT(total * (1.0f / HID) + a.eps));
            fma_bf_chunk(r0, sc, st + 0); fma_bf_chunk(r1, sc, st + 4);
            fma_bf_chunk(r2, sc, st + 8); fma_bf_chunk(r3, sc, st + 12);
        }
        ++k;
    }
    if (tid < 256) {
#pragma unroll
        for (int c = 0; c < 4; ++c) *(uint2*)(rowbuf + c * 1024 + tid * 4) = pack_st4(st + c * 4);
    }
    __syncthreads();
    return true;
}

static constexpr float FP8_MAX = 448.0f;
__device__ __forceinline__ uint2 pack_fp8x8(const float v[8], float inv_scale) {
    float q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) q[k] = fminf(fmaxf(v[k] * inv_scale, -FP8_MAX), FP8_MAX);
    uint32_t p0 = __builtin_amdgcn_cvt_pk_fp8_f32(q[0], q[1], 0u, false);
    p0 = __builtin_amdgcn_cvt_pk_fp8_f32(q[2], q[3], p0, true);
    uint32_t p1 = __builtin_amdgcn_cvt_pk_fp8_f32(q[4], q[5], 0u, false);
    p1 = __builtin_amdgcn_cvt_pk_fp8_f32(q[6], q[7], p1, true);
    return make_uint2(p0, p1);
}
__device__ __forceinline__ float dpp_warp_max64(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x111, 0xf, 0xf, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x112, 0xf, 0xf, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x114, 0xf, 0xf, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x118, 0xf, 0xf, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x142, 0xa, 0xf, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x143, 0xc, 0xf, true)));
    return v;
}

template<bool PUBLISH = false, bool PIPELINE = false>
__device__ __forceinline__ void quantize_reduced(
    const Tp8ColsArgs& a, uint4 reduced, int r, int owner
) {
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    // Each wave owns 512 columns. Quantize the rank-ordered BF16 sum, not the partials.
    float v[8];
    unpack_bf16x8(reduced, v);
    float am = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) am = fmaxf(am, fabsf(v[k]));
    am = dpp_warp_max64(am);
    __shared__ float maxima[8];
    if (lane == 63) maxima[wave] = am;
    __syncthreads();
    float mx = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, maxima[w]);
    float scale = mx > 0.f ? mx / FP8_MAX : 1.0f;
    const uint2 packed = pack_fp8x8(v, 1.f / scale);
    const int idx = r * PACKS_PER_ROW + owner * PACKS_PER_SLICE + lane;
    if constexpr (PUBLISH) {
        using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
        __builtin_amdgcn_raw_buffer_store_b64(
            __builtin_bit_cast(u32x2, packed), make_rsrc(a.out), idx * 8, 0, 16);
    } else {
        a.out[idx] = packed;
    }
    if (tid == 0) {
        if constexpr (PIPELINE)
            __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(scale), make_rsrc(a.scales), 4 * r, 0, 16);
        else
            a.scales[r] = scale;
    }
}

template<bool PUBLISH, bool PIPELINE = false, bool BF16_OUT = false>
__device__ __forceinline__ void finalize_ar(const Tp8ColsArgs& a) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int peer = (a.rank + wave) & 7;
    __shared__ float sums[TOPK * 4];
    __shared__ uint16_t rowbuf[HID];
    __shared__ uint4 payload[8][64];
    __shared__ uint32_t sl;
    const bool active = finalize_row_full_512(a, r, tid, lane, wave, sums, rowbuf);
    if (tid == 0) {
        const uint32_t p = a.slice_state[r];
        sl = p;
        a.slice_state[r] = (p + 1) % 3;
    }
    __syncthreads();
    const uint32_t slot = sl, prev = (slot + 2u) % 3u;
    const rsrc_t mine = make_rsrc(a.peers.inbox[a.rank]);
    const rsrc_t dst = make_rsrc(a.peers.inbox[peer]);
    const uint32_t off = lane * 16;
    const uint4 empty = make_uint4(SENT2, SENT2, SENT2, SENT2);
    uint32_t polls = 0;
    uint64_t start = 0;
    uint4 val = active ? ((const uint4*)rowbuf)[peer * 64 + lane] : make_uint4(0, 0, 0, 0);
    if (wave != 0) {
        bst_x4(dst, s1_off(a, slot, a.rank, r) + off, val);
        const uint32_t src = s1_off(a, slot, peer, r) + off;
        val = bld_x4(mine, src);
        while (has_sentinel(val)) {
            check_wait(a, mine, polls, start);
            val = bld_x4(mine, src);
        }
    }
    payload[peer][lane] = val;
    __syncthreads();
    uint4 values[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) values[k] = payload[k][lane];
    uint4 reduced = reduce_rank_order_8(values);
    if (wave != 0) {
        bst_x4(dst, s2_off(a, slot, a.rank, r) + off, reduced);
        const uint32_t src = s2_off(a, slot, peer, r) + off;
        reduced = bld_x4(mine, src);
        while (has_sentinel(reduced)) {
            check_wait(a, mine, polls, start);
            reduced = bld_x4(mine, src);
        }
        bst_x4(mine, s1_off(a, prev, peer, r) + off, empty);
        bst_x4(mine, s2_off(a, prev, peer, r) + off, empty);
    }
    if constexpr (BF16_OUT) {
        const int idx = r * PACKS_PER_ROW + peer * PACKS_PER_SLICE + lane;
        if constexpr (PUBLISH) {
            __builtin_amdgcn_raw_buffer_store_b128(
                __builtin_bit_cast(u32x4, reduced), make_rsrc(a.out), idx * 16, 0, 16);
        } else {
            ((uint4*)a.out)[idx] = reduced;
        }
    } else {
        quantize_reduced<PUBLISH, PIPELINE>(a, reduced, r, peer);
    }
}

extern "C" __global__ void __launch_bounds__(512) muse_tp8_2s_coop512(Tp8ColsArgs a) {
    finalize_ar<false>(a);
}
extern "C" __global__ void __launch_bounds__(512) muse_tp8_2s_coop512_bf16(Tp8ColsArgs a) {
    finalize_ar<false, false, true>(a);
}

template<bool PUBLISH, bool BF16_OUT = false>
__device__ __forceinline__ void finalize_rs(const Tp8ColsArgs& a);

// The first ROWS workgroups finish a row each. The rest each stream
// 96 or 128 columns of one of two K halves. The resulting grid fits
// the same 256-resident-block requirement as the narrow monokernel.
// There are no dependencies among the weight readers, or from a row
// producer back to them. Both hand-offs have the service's deadline.
struct FinalizeUnpoolArgs {
    Tp8ColsArgs fin;
    const uint4* weight;
    float* partials;
    uint32_t* phase;  // one word per workgroup, separate storage per width
};
static_assert(sizeof(FinalizeUnpoolArgs) == 184);

using f32x4 = float __attribute__((ext_vector_type(4)));
using i32x8 = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ i32x8 fp8_frag(uint4 x, uint4 y) {
    return __builtin_bit_cast(i32x8, (uint4[2]){x, y});
}

template<int ROWS, bool RS = false, bool PIPELINE = false>
__device__ __forceinline__ void finalize_unpool(const FinalizeUnpoolArgs& a) {
    static_assert(ROWS == 32 || ROWS == 64 || ROWS == 128);
    static_assert(!RS || ROWS >= 64);
    constexpr int M = RS ? ROWS / 8 : ROWS;
    const int t = threadIdx.x, b = blockIdx.x;
    if (b < ROWS) {
        if constexpr (RS) {
            finalize_rs<true>(a.fin);
            if (b % 8 != a.fin.rank) return;
        } else {
            finalize_ar<true, PIPELINE>(a.fin);
        }
        const int row = RS ? b / 8 : b;
        // The row stores and matching reads both use SC1 (device scope).
        // Finish every wave's stores before publishing the ready word.
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        if (t == 0) {
            uint32_t epoch = __hip_atomic_load(a.phase + row, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(a.phase + row, epoch + 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        return;
    }

    const int lane = t & 63, wave = t / 64;
    // At eight owned rows, six waves cover 96 columns. Wave 7
    // can then poll without waiting for a preceding weight load.
    constexpr int NW = M == 8 ? 6 : 8;
    const int task = b - ROWS;
    const int tile = M == 8 ? task / 2 : ((task % 8) * 16 + task / 8) % 64;
    const int split = M == 8 ? task % 2 : (task % 8) / 4;
    const int col = (tile * NW + wave) * 16 + (lane & 15);
    const bool compute = M != 8 || (wave < NW && col < 8192);
    __shared__ __align__(16) uint4 x[M][128];
    __shared__ uint32_t target;
    if (t == 0) target = ++a.phase[b];

    // One wave reads a 16 x 2048 FP8 tile. Keep those weights in
    // registers while the missing ranks contribute their expert rows.
    uint4 reg[32];
    if (compute) {
        const uint4* w = a.weight + col * 256 + split * 128 + lane / 16;
#pragma unroll
        for (int i = 0; i < 32; ++i)
            reg[i] = __builtin_bit_cast(uint4, __builtin_nontemporal_load((const u32x4*)(w + i * 4)));
    }
    __builtin_amdgcn_sched_barrier(0);
    __syncthreads();
    const int waiter = t - (M == 8 ? 448 : 0);
    if (uint32_t(waiter) < M) {
        uint32_t polls = 0;
        uint64_t start = 0;
        const rsrc_t mine = make_rsrc(a.fin.peers.inbox[a.fin.rank]);
        while (__hip_atomic_load(a.phase + waiter, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != target)
            check_wait(a.fin, mine, polls, start);
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < M / 4; ++i) {
        int row = i * 4 + t / 128, k = t % 128;
        int off = (row * 256 + split * 128 + k) * 16;
        x[row][k ^ (row & 15)] = __builtin_bit_cast(
            uint4, __builtin_amdgcn_raw_buffer_load_b128(make_rsrc(a.fin.out), off, 0, 16));
    }
    __syncthreads();
    if (!compute) return;
    // Eight owned rows fill the lower half of the MFMA. Duplicate
    // those operands in the high half and suppress its out-of-range stores.
    constexpr int TILES = (M + 15) / 16;
    f32x4 acc[TILES] = {};
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        i32x8 wf = fp8_frag(reg[2 * k], reg[2 * k + 1]);
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
            int r = j * 16 + (lane & (M == 8 ? 7 : 15)), pos = k * 8 + lane / 16;
            i32x8 xf = fp8_frag(x[r][pos ^ (r & 15)], x[r][(pos + 4) ^ (r & 15)]);
            acc[j] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
                xf, wf, acc[j], 0, 0, 0, 127, 0, 127);
        }
    }
#pragma unroll
    for (int j = 0; j < TILES; ++j) {
        const int row = j * 16 + (lane / 16) * 4;
        if (row < M) {
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const int idx = (split * M + row + d) * 8192 + col;
                if constexpr (PIPELINE)
                    __builtin_amdgcn_raw_buffer_store_b32(
                        __float_as_uint(acc[j][d]), make_rsrc(a.partials), idx * 4, 0, 16);
                else
                    a.partials[idx] = acc[j][d];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void muse_tp8_fin_unpool32(FinalizeUnpoolArgs a) {
    finalize_unpool<32>(a);
}
extern "C" __global__ __launch_bounds__(512, 1) void muse_tp8_fin_unpool64(FinalizeUnpoolArgs a) {
    finalize_unpool<64>(a);
}

// Rows are interleaved by owner in the launch order, contiguous in the
// model. Every rank sends the first row to every owner, even for an empty
// route. This bounds the skew between launches without relying on a later
// collective: graph-capture warmup can substitute a local zero fill for AG.
template<bool PUBLISH, bool BF16_OUT>
__device__ __forceinline__ void finalize_rs(const Tp8ColsArgs& a) {
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int dest = b % 8, j = b / 8;
    const int r = dest * (a.rows / 8) + j;
    // Even empty rows must advance once on every rank. Publish the old
    // phase before a non-owner wave can return without touching the inbox.
    __shared__ uint32_t slot;
    if (tid == 0) {
        const uint32_t current = a.slice_state[b];
        slot = current;
        a.slice_state[b] = (current + 1u) % 3u;
    }
    __syncthreads();
    __shared__ float sums[TOPK * 4];
    __shared__ uint16_t rowbuf[HID];
    const bool local = finalize_row_full_512(a, r, tid, lane, wave, sums, rowbuf);
    const uint4 v0 = local ? ((const uint4*)rowbuf)[tid] : make_uint4(0, 0, 0, 0);
    const uint32_t off = tid * 16u;
    if (dest != a.rank) {
        if (!local && j != 0) return;
        bst_x4(make_rsrc(a.peers.inbox[dest]), s1_off(a, slot, a.rank, 8 * j) + off, v0);
        return;
    }

    const rsrc_t my = make_rsrc(a.peers.inbox[a.rank]);
    const uint4 sent = make_uint4(SENT2, SENT2, SENT2, SENT2);
    // All ranks read the same gathered top-8 IDs. An unselected rank
    // contributes a positive zero without publishing anything.
    uint32_t mask = j == 0 ? 0xffu : 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) mask |= 1u << (uint32_t(a.ids[r * 8 + i]) >> 5);
    uint4 vals[8];
    uint32_t pending = 0, polls = 0;
    uint64_t start = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        vals[k] = make_uint4(0, 0, 0, 0);
        if (k == a.rank) vals[k] = v0;
        else if ((mask >> k) & 1u) {
            vals[k] = bld_x4(my, s1_off(a, slot, k, 8 * j) + off);
            if (has_sentinel(vals[k])) pending |= 1u << k;
        }
    }
    while (pending) {
        check_wait(a, my, polls, start);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (pending & (1u << k)) {
                vals[k] = bld_x4(my, s1_off(a, slot, k, 8 * j) + off);
                if (!has_sentinel(vals[k])) pending &= ~(1u << k);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (k != a.rank && ((mask >> k) & 1u))
            bst_x4(my, s1_off(a, slot, k, 8 * j) + off, sent);

    uint4 reduced = reduce_rank_order_8(vals);
    if constexpr (BF16_OUT) {
        const int idx = j * PACKS_PER_ROW + wave * PACKS_PER_SLICE + lane;
        if constexpr (PUBLISH) {
            __builtin_amdgcn_raw_buffer_store_b128(
                __builtin_bit_cast(u32x4, reduced), make_rsrc(a.out), idx * 16, 0, 16);
        } else {
            ((uint4*)a.out)[idx] = reduced;
        }
    } else {
        quantize_reduced<PUBLISH>(a, reduced, j, wave);
    }
}

// At 512 rows, two workgroups per CU let senders progress while their
// neighbors poll. The packed conversion keeps the four waves/SIMD spill-free.
extern "C" __global__ __attribute__((amdgpu_waves_per_eu(4))) void __launch_bounds__(512) muse_tp8_rs512(Tp8ColsArgs a) {
    finalize_rs<false>(a);
}
extern "C" __global__ __attribute__((amdgpu_waves_per_eu(4))) void __launch_bounds__(512) muse_tp8_rs512_bf16(Tp8ColsArgs a) {
    finalize_rs<false, true>(a);
}

extern "C" __global__ __launch_bounds__(512, 1) void muse_tp8_fin_rs_unpool64(FinalizeUnpoolArgs a) {
    finalize_unpool<64, true>(a);
}
extern "C" __global__ __launch_bounds__(512, 1) void muse_tp8_fin_rs_unpool128(FinalizeUnpoolArgs a) {
    finalize_unpool<128, true>(a);
}

// BF16 fused finalize + unpool: producer publishes reduced BF16 rows directly.
// Consumer preloads PRELOAD/64 of the 2048-K BF16 weight tile into VGPRs during
// the xGMI finalize wait (up to 78% of W_unpool hidden behind finalize_rs!).
template<int ROWS, bool RS = false, bool PIPELINE = false, int PRELOAD = 32>
__device__ __forceinline__ void finalize_unpool_bf16(const FinalizeUnpoolArgs& a) {
    static_assert(ROWS == 32 || ROWS == 64 || ROWS == 128);
    static_assert(!RS || ROWS >= 64);
    static_assert(PRELOAD >= 32 && PRELOAD <= 64);
    constexpr int M = RS ? ROWS / 8 : ROWS;
    const int t = threadIdx.x, b = blockIdx.x;
    if (b < ROWS) {
        if constexpr (RS) {
            finalize_rs<true, true>(a.fin);
            if (b % 8 != a.fin.rank) return;
        } else {
            finalize_ar<true, PIPELINE, true>(a.fin);
        }
        const int row = RS ? b / 8 : b;
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        if (t == 0) {
            uint32_t epoch = __hip_atomic_load(a.phase + row, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(a.phase + row, epoch + 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        return;
    }

    const int lane = t & 63, wave = t / 64, q = lane >> 4, r = lane & 15;
    constexpr int NW = M == 8 ? 6 : 8;
    const int task = b - ROWS;
    const int tile = M == 8 ? task / 2 : ((task % 8) * 16 + task / 8) % 64;
    const int split = M == 8 ? task % 2 : (task % 8) / 4;
    const int col = (tile * NW + wave) * 16 + r;
    const bool compute = M != 8 || (wave < NW && col < 8192);
    __shared__ __align__(16) u32x4 x[M][128];
    __shared__ uint32_t target;
    if (t == 0) target = ++a.phase[b];

    const u32x4* w0 = ((const u32x4*)a.weight) + col * 512 + split * 256 + q;
    u32x4 reg[PRELOAD];
    if (compute) {
#pragma unroll
        for (int i = 0; i < PRELOAD; ++i)
            reg[i] = __builtin_nontemporal_load(w0 + i * 4);
    }
    __builtin_amdgcn_sched_barrier(0);
    __syncthreads();
    const int waiter = t - (M == 8 ? 448 : 0);
    if (uint32_t(waiter) < M) {
        uint32_t polls = 0;
        uint64_t start = 0;
        const rsrc_t mine = make_rsrc(a.fin.peers.inbox[a.fin.rank]);
        while (__hip_atomic_load(a.phase + waiter, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != target)
            check_wait(a.fin, mine, polls, start);
    }
    __syncthreads();

    const rsrc_t xbuf = make_rsrc(a.fin.out);
#pragma unroll
    for (int i = 0; i < M / 4; ++i) {
        int row = i * 4 + t / 128, k = t % 128;
        int off = (row * 512 + split * 256 + k) * 16;
        x[row][k ^ (row & 15)] = __builtin_amdgcn_raw_buffer_load_b128(xbuf, off, 0, 16);
    }
    __syncthreads();

    constexpr int TILES = (M + 15) / 16;
    constexpr int REM = 64 - PRELOAD;
    f32x4 acc[TILES] = {};
    if (compute) {
        if constexpr (M == 16 && PRELOAD == 32) {
            for (int g = 0; g < 4; ++g) {
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const int k = g * 8 + kk;
                    b8 wf = __builtin_bit_cast(b8, reg[k]);
#pragma unroll
                    for (int j = 0; j < TILES; ++j) {
                        int row = j * 16 + (lane & 15);
                        int pos = k * 4 + q;
                        b8 xf = __builtin_bit_cast(b8, x[row][pos ^ (row & 15)]);
                        acc[j] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(xf, wf, acc[j], 0, 0, 0);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const int k = g * 8 + kk;
                    reg[k] = __builtin_nontemporal_load(w0 + (32 + k) * 4);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                b8 wf = __builtin_bit_cast(b8, reg[k]);
#pragma unroll
                for (int j = 0; j < TILES; ++j) {
                    int row = j * 16 + (lane & (M == 8 ? 7 : 15));
                    int pos = k * 4 + q;
                    b8 xf = __builtin_bit_cast(b8, x[row][pos ^ (row & 15)]);
                    acc[j] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(xf, wf, acc[j], 0, 0, 0);
                }
                if (k < REM)
                    reg[k] = __builtin_nontemporal_load(w0 + (PRELOAD + k) * 4);
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < M / 4; ++i) {
        int row = i * 4 + t / 128, k = t % 128;
        int off = (row * 512 + split * 256 + 128 + k) * 16;
        x[row][k ^ (row & 15)] = __builtin_amdgcn_raw_buffer_load_b128(xbuf, off, 0, 16);
    }
    __syncthreads();

    if (!compute) return;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        const int idx = (32 + k < PRELOAD) ? (32 + k) : (32 + k - PRELOAD);
        b8 wf = __builtin_bit_cast(b8, reg[idx]);
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
            int row = j * 16 + (lane & (M == 8 ? 7 : 15));
            int pos = k * 4 + q;
            b8 xf = __builtin_bit_cast(b8, x[row][pos ^ (row & 15)]);
            acc[j] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(xf, wf, acc[j], 0, 0, 0);
        }
    }
#pragma unroll
    for (int j = 0; j < TILES; ++j) {
        const int row = j * 16 + q * 4;
        if (row < M) {
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const int idx = (split * M + row + d) * 8192 + col;
                if constexpr (PIPELINE)
                    __builtin_amdgcn_raw_buffer_store_b32(
                        __float_as_uint(acc[j][d]), make_rsrc(a.partials), idx * 4, 0, 16);
                else
                    a.partials[idx] = acc[j][d];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void muse_tp8_fin_unpool32_bf16(FinalizeUnpoolArgs a) {
    finalize_unpool_bf16<32, false, false, 32>(a);
}
extern "C" __global__ __launch_bounds__(512, 1) void muse_tp8_fin_unpool64_bf16(FinalizeUnpoolArgs a) {
    finalize_unpool_bf16<64, false, false, 32>(a);
}
extern "C" __global__ __launch_bounds__(512, 1) void muse_tp8_fin_rs_unpool64_bf16(FinalizeUnpoolArgs a) {
    finalize_unpool_bf16<64, true, false, 52>(a);
}
extern "C" __global__ __launch_bounds__(512, 1) void muse_tp8_fin_rs_unpool128_bf16(FinalizeUnpoolArgs a) {
    finalize_unpool_bf16<128, true, false, 32>(a);
}

struct FillArgs {
    uint4* p;
    uint64_t n16;
};
static_assert(sizeof(FillArgs) == 16, "FillArgs is mirrored by a ctypes struct");
extern "C" __global__ void muse_tp8_cols_fill(FillArgs a) {
    const uint4 s = make_uint4(SENT2, SENT2, SENT2, SENT2);
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < a.n16;
         i += (uint64_t)gridDim.x * blockDim.x) {
        a.p[i] = s;
    }
}

// All 256 workgroups fit in one wave of scheduling on MI355X. The
// unpool and QKV readers wait only for earlier groups. Each phase has
// 32 copies, one per reader family, and advances only on 32-row calls.
struct FinalizeQkvArgs {
    FinalizeUnpoolArgs unpool;
    BoundaryArgs bnd;
    const u32x4* w;
    float* p;
    uint32_t* seq;

    __device__ void wait(int index, uint32_t epoch) const {
        const auto& a = unpool.fin;
        uint32_t polls = 0;
        uint64_t start = 0;
        const auto mine = make_rsrc(a.peers.inbox[a.rank]);
        while (__hip_atomic_load(seq + index, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != epoch)
            check_wait(a, mine, polls, start);
    }
    __device__ float row_scale(int r) const {
        return __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(make_rsrc(bnd.xs), 4 * r, 0, 16));
    }
    __device__ void await_unpool(int r, uint32_t epoch) const {
        __builtin_amdgcn_sched_barrier(0);
        if (threadIdx.x < 128) wait(256 + r * 128 + threadIdx.x, epoch);
        __syncthreads();
    }
    __device__ void await_input(int r, uint32_t epoch) const {
        wait(256 + 32 * 128 + (blockIdx.x % 32) * 64 + r, epoch);
    }
    __device__ void publish(int base, int pitch, uint32_t epoch) const {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        if (threadIdx.x < 32)
            __hip_atomic_store(seq + base + threadIdx.x * pitch, epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
};
static_assert(sizeof(FinalizeQkvArgs) == 296);

extern "C" __global__ __launch_bounds__(512, 1) void muse_tp8_fin_qkv32(FinalizeQkvArgs a) {
    const int b = blockIdx.x;
    __shared__ uint32_t epoch;
    if (threadIdx.x == 0) epoch = ++a.seq[b];
    __syncthreads();
    if (b < 160) {
        finalize_unpool<32, false, true>(a.unpool);
        if (b < 32) {
            // The row producer also consumes the two FP32 unpool halves.
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __syncthreads();
            normalize_for_qkv<32>(a, b, epoch);
            a.publish(256 + 32 * 128 + b, 64, epoch);
            return;
        }
        a.publish(256 + b - 32, 128, epoch);
        if (b >= 128) return;
    }
    // 96 groups preload BF16 weights immediately. The first 96 unpool
    // tiles cover the rest of the QKV projection once their stores drain.
    const int id = b >= 160 ? b - 160 : b - 32 + 96;
    project_qkv_tile<32, 32>(a, id, epoch);
}

extern "C" __global__ __launch_bounds__(512, 1) void muse_tp8_fin_qkv32_bf16(FinalizeQkvArgs a) {
    const int b = blockIdx.x;
    __shared__ uint32_t epoch;
    if (threadIdx.x == 0) epoch = ++a.seq[b];
    __syncthreads();
    if (b < 160) {
        finalize_unpool_bf16<32, false, true, 52>(a.unpool);
        if (b < 32) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __syncthreads();
            normalize_for_qkv<32, FinalizeQkvArgs, false>(a, b, epoch);
            a.publish(256 + 32 * 128 + b, 64, epoch);
            return;
        }
        a.publish(256 + b - 32, 128, epoch);
        if (b >= 128) return;
    }
    const int id = b >= 160 ? b - 160 : b - 32 + 96;
    project_qkv_tile<32, 32>(a, id, epoch);
}

// Column-sharded BF16 unpool fused with finalize_ar: each rank reads only its
// 1024 output columns of W_unpool (8.39 MiB, 8x less HBM than replicated BF16,
// 4x less than FP8), preloaded 100% into 64 VGPRs during finalize_ar wait,
// computes exact FP32 K=4096 dot products, and pushes BF16 slices directly
// to peers' IPC buffer (128 KiB at M=64, 256 KiB at M=128, 448 KiB at M=32).
static constexpr uint32_t COL_BANK_BYTES = 32u * 8192u * 2u;  // 512 KiB
static constexpr uint32_t COL_READY_OFF = 2u * COL_BANK_BYTES;

struct ColUnpoolArgs {
    Tp8ColsArgs fin;
    const u32x4* weight;     // [8192, 4096] BF16 (read [rank*1024 .. (rank+1)*1024))
    Peers8 col_peers;        // 8 peers' [2 banks x 512 KiB | 2x8x16B ready | 16B fail]
    uint32_t* phase;         // [ROWS + 64]
    uint32_t* done;          // [2] per-bank CTA completion counters
    uint32_t* col_epoch;     // [2] per-bank epoch counters
    uint32_t bank;
    uint32_t _pad;
};
static_assert(sizeof(ColUnpoolArgs) == 264);

template<int ROWS, bool SCATTER_OWNERS>
__device__ __forceinline__ void finalize_col_unpool_bf16(const ColUnpoolArgs& a) {
    static_assert(ROWS == 32 || ROWS == 64 || ROWS == 128);
    const int t = threadIdx.x, b = blockIdx.x;
    if (b < ROWS) {
        finalize_ar<true, false, true>(a.fin);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        if (t == 0) {
            uint32_t ep = __hip_atomic_load(a.phase + b, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(a.phase + b, ep + 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        return;
    }

    const int tile = b - ROWS;  // 0..63 -> 16 output columns per CTA
    const int wave = t >> 6, lane = t & 63, q = lane >> 4, r = lane & 15;
    const int col0 = a.fin.rank * 1024 + tile * 16;
    const int col = col0 + r;
    __shared__ uint32_t target;
    if (t == 0) target = ++a.phase[b];

    // Preload 100% of this CTA's 16x4096 BF16 weight slice (16 uint4 = 64 VGPRs/lane).
    const u32x4* wp = a.weight + (size_t)col * 512 + wave * 64 + q;
    u32x4 reg[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) reg[k] = __builtin_nontemporal_load(wp + 4 * k);
    __builtin_amdgcn_sched_barrier(0);
    __syncthreads();

    if (t < ROWS) {
        uint32_t polls = 0;
        uint64_t start = 0;
        const rsrc_t mine = make_rsrc(a.fin.peers.inbox[a.fin.rank]);
        while (__hip_atomic_load(a.phase + t, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != target)
            check_wait(a.fin, mine, polls, start);
    }
    __syncthreads();

    __shared__ union {
        u32x4 x[16][512];
        float red[8][16][16];
    } sm;

    const rsrc_t xbuf = make_rsrc(a.fin.out);
    const int col_u4 = col0 >> 3;  // in 8-BF16 uint4 units (1024 per row)
    for (int m0 = 0; m0 < ROWS; m0 += 16) {
        if (m0) __syncthreads();
#pragma unroll
        for (int row = 0; row < 16; ++row) {
            sm.x[row][t ^ row] = __builtin_amdgcn_raw_buffer_load_b128(
                xbuf, ((m0 + row) * 512 + t) * 16, 0, 16);
        }
        __syncthreads();
        f32x4 acc = {};
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            int pos = wave * 64 + k * 4 + q;
            b8 xf = __builtin_bit_cast(b8, sm.x[r][pos ^ r]);
            b8 wf = __builtin_bit_cast(b8, reg[k]);
            acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(xf, wf, acc, 0, 0, 0);
        }
        __syncthreads();
#pragma unroll
        for (int d = 0; d < 4; ++d) sm.red[wave][q * 4 + d][r] = acc[d];
        __syncthreads();
        if (t < 32) {
            const int row = t >> 1, half = t & 1;
            float vals[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                float s = sm.red[0][row][half * 8 + c];
#pragma unroll
                for (int w = 1; w < 8; ++w) s += sm.red[w][row][half * 8 + c];
                vals[c] = s;
            }
            const uint4 pkt = pack_bf16x8(vals);
            const int grow = m0 + row;
            if constexpr (SCATTER_OWNERS) {
                constexpr int H = ROWS / 8;
                const int dest = grow / H, lrow = grow % H;
                const uint32_t off = a.bank * COL_BANK_BYTES + (uint32_t)(lrow * 1024 + col_u4 + half) * 16u;
                bst_x4(make_rsrc(a.col_peers.inbox[dest]), off, pkt);
            } else {
                const uint32_t off = a.bank * COL_BANK_BYTES + (uint32_t)(grow * 1024 + col_u4 + half) * 16u;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = (a.fin.rank + tile + j) & 7;
                    bst_x4(make_rsrc(a.col_peers.inbox[d]), off, pkt);
                }
            }
        }
    }

    // Drain remote stores before signaling peers.
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (t == 0) {
        uint32_t old = __hip_atomic_fetch_add(a.done + a.bank, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (old == 63u) {
            a.done[a.bank] = 0u;
            uint32_t ep = ++a.col_epoch[a.bank];
            const uint4 sig = make_uint4(ep, ep, ep, ep);
            const uint32_t roff = COL_READY_OFF + (a.bank * 8u + (uint32_t)a.fin.rank) * 16u;
#pragma unroll
            for (int d = 0; d < 8; ++d) bst_x4(make_rsrc(a.col_peers.inbox[d]), roff, sig);
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void muse_tp8_fin_col_unpool32_bf16(ColUnpoolArgs a) {
    finalize_col_unpool_bf16<32, false>(a);
}
extern "C" __global__ __launch_bounds__(512, 1) void muse_tp8_fin_col_unpool64_bf16(ColUnpoolArgs a) {
    finalize_col_unpool_bf16<64, true>(a);
}
extern "C" __global__ __launch_bounds__(512, 1) void muse_tp8_fin_col_unpool128_bf16(ColUnpoolArgs a) {
    finalize_col_unpool_bf16<128, true>(a);
}

// Wait for all 8 peers' column-sharded BF16 unpool pushes into bank before consuming.
struct ColWaitArgs {
    Peers8 col_peers;
    uint32_t* wait_epoch;   // [2] per-bank expected epoch
    uint32_t rank;
    uint32_t bank;
    uint64_t deadline_ticks;
};
static_assert(sizeof(ColWaitArgs) == 88);

extern "C" __global__ void muse_tp8_col_wait(ColWaitArgs a) {
    const int tid = threadIdx.x;
    if (tid < 8) {
        const uint32_t ep = __shfl(tid == 0 ? a.wait_epoch[a.bank] + 1u : 0u, 0);
        if (tid == 0) a.wait_epoch[a.bank] = ep;
        const rsrc_t mine = make_rsrc(a.col_peers.inbox[a.rank]);
        const uint32_t roff = COL_READY_OFF + (a.bank * 8u + (uint32_t)tid) * 16u;
        const uint32_t foff = COL_READY_OFF + 256u;
        uint32_t polls = 0;
        uint64_t start = 0;
        while (int(bld_x4(mine, roff).x - ep) < 0) {
            if ((++polls & 255u) == 0) {
                const uint64_t now = __builtin_amdgcn_s_memrealtime();
                if (!start) start = now;
                if (bld_x4(mine, foff).x != 0u) __builtin_trap();
                if (now - start > a.deadline_ticks) {
                    for (int p = 0; p < 8; ++p)
                        bst_x4(make_rsrc(a.col_peers.inbox[p]), foff, make_uint4(1, 1, 1, 1));
                    __threadfence_system();
                    __builtin_trap();
                }
            }
        }
    }
}

// Single-launch fused finalize_ar + column-sharded BF16 unpool (8.39 MiB/rank) +
// boundary + next BF16 QKV for M=32 (H=32) and M=64 (H=8, sharded)!
static constexpr uint32_t SHARD_STRIDE_CQ = 64 * (2048 + 128 + 8 * 64);
static constexpr uint32_t SHARD_READY_CQ = 2 * SHARD_STRIDE_CQ;
static constexpr uint32_t FFN_SLOT_CQ = 65;
static constexpr uint32_t SHARD_FAIL_CQ = SHARD_READY_CQ + (FFN_SLOT_CQ + 64) * 128;
static constexpr uint32_t FFN_START_CQ = SHARD_FAIL_CQ + 128;
static constexpr uint32_t FFN_PLANE_CQ = 512 * 8192 * 2;

struct ColShardPeers {
    Peers8 peers;
    uint32_t* phase;
    uint32_t rank;
    uint32_t bank;
    uint64_t limit;
};
static_assert(sizeof(ColShardPeers) == 88);

struct ColQkvArgs {
    ColUnpoolArgs col;
    BoundaryArgs bnd;
    const u32x4* w;
    float* p;
    uint32_t* seq;          // [256 + 32 * 64]
    uint32_t* wait_epoch;   // [2 * 32]
    ColShardPeers shard;    // used only when SCATTER_OWNERS == true (M=64)

    __device__ float row_scale(int) const { return 1.f; }
    __device__ void await_unpool(int r, uint32_t) const {
        const int tid = threadIdx.x;
        if (tid < 8) {
            const uint32_t slot = (col.fin.rows == 64 ? 16u : 0u) + col.bank * 8u;
            const int idx = (int)col.bank * 32 + r;
            const uint32_t ep = __shfl(tid == 0 ? wait_epoch[idx] + 1u : 0u, 0);
            if (tid == 0) wait_epoch[idx] = ep;
            const rsrc_t mine = make_rsrc(col.col_peers.inbox[col.fin.rank]);
            const uint32_t roff = COL_READY_OFF + (slot + (uint32_t)tid) * 16u;
            const uint32_t foff = COL_READY_OFF + 512u;
            uint32_t polls = 0;
            uint64_t start = 0;
            while (int(bld_x4(mine, roff).x - ep) < 0) {
                if ((++polls & 255u) == 0) {
                    const uint64_t now = __builtin_amdgcn_s_memrealtime();
                    if (!start) start = now;
                    if (bld_x4(mine, foff).x != 0u) __builtin_trap();
                    if (now - start > col.fin.deadline_ticks) {
                        for (int q = 0; q < 8; ++q)
                            bst_x4(make_rsrc(col.col_peers.inbox[q]), foff, make_uint4(1, 1, 1, 1));
                        __threadfence_system();
                        __builtin_trap();
                    }
                }
            }
        }
        __syncthreads();
    }
    __device__ void send(int c, uint4 v) const {
        const int row = blockIdx.x;
        const int start = FFN_START_CQ + (int)shard.bank * FFN_PLANE_CQ;
        const int slot = ((int)shard.rank * 8 + row) * 1024 + c;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int peer = (j + (int)shard.rank + row) & 7;
            reinterpret_cast<uint4*>(shard.peers.inbox[peer] + start)[slot] = v;
        }
    }
    __device__ void sync() const {
        const int tid = threadIdx.x;
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        if (tid < 8) {
            const int index = FFN_SLOT_CQ + blockIdx.x;
            const uint32_t ep = __shfl(tid == 0 ? shard.phase[index] + 1u : 0u, 0);
            if (tid == 0) shard.phase[index] = ep;
            if (tid != (int)shard.rank) {
                const uint32_t off = SHARD_READY_CQ + index * 128u;
                const rsrc_t mine = make_rsrc(shard.peers.inbox[shard.rank]);
                asm volatile("" ::: "memory");
                bst_x4(make_rsrc(shard.peers.inbox[tid]), off + shard.rank * 16u, make_uint4(ep, ep, ep, ep));
                uint32_t checks = 0;
                uint64_t start = 0;
                while (int(bld_x4(mine, off + (uint32_t)tid * 16u).x - ep) < 0) {
                    if ((++checks & 255u) == 0) {
                        const uint64_t now = __builtin_amdgcn_s_memrealtime();
                        if (!start) start = now;
                        auto* fail = (uint32_t*)(shard.peers.inbox[shard.rank] + SHARD_FAIL_CQ);
                        if (__hip_atomic_load(fail, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) __builtin_trap();
                        if (now - start > shard.limit) {
                            for (int d = 0; d < 8; ++d) {
                                auto* dest = (uint32_t*)(shard.peers.inbox[d] + SHARD_FAIL_CQ);
                                __hip_atomic_store(dest, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                            }
                            __threadfence_system();
                            __builtin_trap();
                        }
                    }
                }
                asm volatile("" ::: "memory");
            }
        }
    }
    __device__ void await_input(int r, uint32_t epoch) const {
        uint32_t polls = 0;
        uint64_t start = 0;
        const rsrc_t mine = make_rsrc(col.fin.peers.inbox[col.fin.rank]);
        const uint32_t* word = seq + 256 + (blockIdx.x & 31) * 64 + r;
        while (__hip_atomic_load(word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != epoch)
            check_wait(col.fin, mine, polls, start);
    }
    __device__ void publish_row32(int r, uint32_t epoch) const {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        if (threadIdx.x < 32)
            __hip_atomic_store(seq + 256 + threadIdx.x * 64 + r, epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
};
static_assert(sizeof(ColQkvArgs) == 472);

template<int ROWS, int H, bool SCATTER_OWNERS>
__device__ __forceinline__ void finalize_col_qkv_bf16(const ColQkvArgs& a) {
    static_assert((ROWS == 32 && H == 32 && !SCATTER_OWNERS) || (ROWS == 64 && H == 8 && SCATTER_OWNERS));
    const int b = blockIdx.x, t = threadIdx.x;
    __shared__ uint32_t epoch;
    if (t == 0) epoch = ++a.seq[b];
    __syncthreads();

    __shared__ union {
        u32x4 x[16][512];
        float red[8][16][16];
        u32x4 qkv[(ROWS == 32 ? 32 : 64) * 128];
    } sm;

    if (b < ROWS) {
        finalize_ar<true, false, true>(a.col.fin);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        if (t == 0) {
            uint32_t ep = __hip_atomic_load(a.col.phase + b, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(a.col.phase + b, ep + 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        if (b < H) {
            // Data-as-flag sentinel receive: each thread polls its own two uint4s
            // in col_buf[bank], clears them back to SENT2, and runs exact boundary.
            const auto& x = a.bnd;
            __shared__ __align__(16) float sums[32];
            uint4 pw[2], nw[2];
            f8x st[2], al[2], be[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int p = t + j * 512;
                pw[j] = x.post_w[p]; nw[j] = x.next_w[p];
                st[j] = ((const f8x*)x.stream)[b * 1024 + p];
                al[j] = ((const f8x*)x.alpha)[p]; be[j] = ((const f8x*)x.beta)[p];
            }
            const rsrc_t cbuf = make_rsrc(a.col.col_peers.inbox[a.col.fin.rank]);
            const rsrc_t fmine = make_rsrc(a.col.fin.peers.inbox[a.col.fin.rank]);
            const uint32_t bank_off = a.col.bank * COL_BANK_BYTES;
            const uint4 empty = make_uint4(SENT2, SENT2, SENT2, SENT2);
            float u[2][8], ns[2][8];
            uint32_t polls = 0;
            uint64_t start = 0;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t off = bank_off + (uint32_t)(b * 1024 + t + 512 * j) * 16u;
                uint4 v = bld_x4(cbuf, off);
                while (has_sentinel(v)) {
                    check_wait(a.col.fin, fmine, polls, start);
                    v = bld_x4(cbuf, off);
                }
                bst_x4(cbuf, off, empty);
                unpack_bf16x8(v, u[j]);
                float w[8];
                unpack_bf16x8(pw[j], w);
#pragma unroll
                for (int k = 0; k < 8; ++k) u[j][k] *= w[k];
                round_bf16x8_inplace(u[j]);
                float ss = 0.f;
#pragma unroll
                for (int k = 0; k < 8; ++k) ss += u[j][k] * u[j][k];
                ss = dpp_warp_sum64(ss);
                if ((t & 63) == 63) sums[j * 8 + (t >> 6)] = ss;
            }
            __syncthreads();
            float r1 = 1.f / __builtin_amdgcn_sqrtf(total16(sums) * (1.f / 8192.f) + 1e-8f);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int k = 0; k < 8; ++k) u[j][k] *= r1;
                round_bf16x8_inplace(u[j]);
                float ss = 0.f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float v = al[j][k] * st[j][k] + be[j][k] * u[j][k];
                    ns[j][k] = v;
                    ss += v * v;
                }
                if (x.aux_out) x.aux_out[b * x.aux_stride_u4 + t + j * 512] = pack_bf16x8(ns[j]);
                __builtin_memcpy(x.stream + (b * 1024 + t + j * 512) * 8, ns[j], 32);
                ss = dpp_warp_sum64(ss);
                if ((t & 63) == 63) sums[16 + j * 8 + (t >> 6)] = ss;
            }
            __syncthreads();
            float r2 = 1.f / __builtin_amdgcn_sqrtf(total16(sums + 16) * (1.f / 8192.f) + 1e-5f);
            const rsrc_t obuf = make_rsrc(x.out_next);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float w[8]; unpack_bf16x8(nw[j], w);
#pragma unroll
                for (int k = 0; k < 8; ++k) ns[j][k] = ns[j][k] * r2 * w[k];
                const uint4 pkt = pack_bf16x8(ns[j]);
                if constexpr (SCATTER_OWNERS)
                    a.send(t + 512 * j, pkt);
                else
                    __builtin_amdgcn_raw_buffer_store_b128(
                        __builtin_bit_cast(u32x4, pkt), obuf,
                        (b * 1024 + t + j * 512) * 16, 0, 16);
            }
            if constexpr (SCATTER_OWNERS) a.sync();
            a.publish_row32(b, epoch);
        }
        return;
    }

    if (b < ROWS + 64) {
        const int tile = b - ROWS;
        const int wave = t >> 6, lane = t & 63, q = lane >> 4, r = lane & 15;
        const int col0 = a.col.fin.rank * 1024 + tile * 16;
        const int col = col0 + r;
        __shared__ uint32_t target;
        if (t == 0) target = ++a.col.phase[b];
        const u32x4* wp = a.col.weight + (size_t)col * 512 + wave * 64 + q;
        u32x4 reg[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) reg[k] = __builtin_nontemporal_load(wp + 4 * k);
        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();
        if (t < ROWS) {
            uint32_t polls = 0;
            uint64_t start = 0;
            const rsrc_t mine = make_rsrc(a.col.fin.peers.inbox[a.col.fin.rank]);
            while (__hip_atomic_load(a.col.phase + t, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != target)
                check_wait(a.col.fin, mine, polls, start);
        }
        __syncthreads();
        const rsrc_t xbuf = make_rsrc(a.col.fin.out);
        const int col_u4 = col0 >> 3;
        for (int m0 = 0; m0 < ROWS; m0 += 16) {
            if (m0) __syncthreads();
#pragma unroll
            for (int row = 0; row < 16; ++row) {
                sm.x[row][t ^ row] = __builtin_amdgcn_raw_buffer_load_b128(
                    xbuf, ((m0 + row) * 512 + t) * 16, 0, 16);
            }
            __syncthreads();
            f32x4 acc = {};
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                int pos = wave * 64 + k * 4 + q;
                b8 xf = __builtin_bit_cast(b8, sm.x[r][pos ^ r]);
                b8 wf = __builtin_bit_cast(b8, reg[k]);
                acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(xf, wf, acc, 0, 0, 0);
            }
            __syncthreads();
#pragma unroll
            for (int d = 0; d < 4; ++d) sm.red[wave][q * 4 + d][r] = acc[d];
            __syncthreads();
            if constexpr (SCATTER_OWNERS) {
                if (t < 32) {
                    const int row = t >> 1, half = t & 1;
                    float vals[8];
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float s = sm.red[0][row][half * 8 + c];
#pragma unroll
                        for (int w = 1; w < 8; ++w) s += sm.red[w][row][half * 8 + c];
                        vals[c] = s;
                    }
                    const uint4 pkt = pack_acc(vals);
                    const int grow = m0 + row;
                    const int dest = grow / H, lrow = grow % H;
                    const uint32_t off = a.col.bank * COL_BANK_BYTES + (uint32_t)(lrow * 1024 + col_u4 + half) * 16u;
                    bst_x4(make_rsrc(a.col.col_peers.inbox[dest]), off, pkt);
                }
            } else {
                // Coalesced sentinel push: 32 threads (16 rows x 2 halves) pack
                // canonicalized BF16 (no -0.0) and push peer-by-peer!
                if (t < 32) {
                    const int row = t >> 1, half = t & 1;
                    float vals[8];
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float s = sm.red[0][row][half * 8 + c];
#pragma unroll
                        for (int w = 1; w < 8; ++w) s += sm.red[w][row][half * 8 + c];
                        vals[c] = s;
                    }
                    const uint4 pkt = pack_acc(vals);
                    const int grow = m0 + row;
                    const uint32_t off = a.col.bank * COL_BANK_BYTES + (uint32_t)(grow * 1024 + col_u4 + half) * 16u;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int d = (a.col.fin.rank + tile + j) & 7;
                        bst_x4(make_rsrc(a.col.col_peers.inbox[d]), off, pkt);
                    }
                }
            }
        }
        constexpr int EXTRA = 192 - (256 - ROWS - 64);
        if (tile >= EXTRA) return;
        const int id = (256 - ROWS - 64) + tile;
        __syncthreads();
        project_qkv_tile_sm<ROWS, H>(a, id % 8 * 24 + id / 8, epoch, sm.qkv);
        return;
    }

    const int id = b - (ROWS + 64);
    project_qkv_tile_sm<ROWS, H>(a, id % 8 * 24 + id / 8, epoch, sm.qkv);
}

extern "C" __global__ __launch_bounds__(512, 1) void muse_tp8_fin_col_qkv32_bf16(ColQkvArgs a) {
    finalize_col_qkv_bf16<32, 32, false>(a);
}
extern "C" __global__ __launch_bounds__(512, 1) void muse_tp8_fin_col_qkv64_bf16(ColQkvArgs a) {
    finalize_col_qkv_bf16<64, 8, true>(a);
}
