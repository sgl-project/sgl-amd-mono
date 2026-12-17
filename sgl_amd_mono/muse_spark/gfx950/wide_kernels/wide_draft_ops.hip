// SPDX-License-Identifier: Apache-2.0
// Fused DFlash2 wide draft sublayer transition on gfx950 (TP8):
//   all_reduce (M=32/64/128) or push reduce_scatter (M=256/512 -> H=32/64)
//   + grouped dynamic conv_finish (taps=2, group_size=16, block_size=8)
//   + residual add + RMSNorm
//   + overlapped next-sublayer kernel_projection ([8, H, 2048] FP32 partials).
// Every consumer CTA preloads 100% of W_kp (33.5 MiB) into 128 VGPRs while
// the H producer CTAs exchange partial sums over xGMI.
#include <hip/hip_runtime.h>
#include <cstdint>

using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
using b8 = __bf16 __attribute__((ext_vector_type(8)));
using f32x4 = float __attribute__((ext_vector_type(4)));
using rsrc_t = __amdgpu_buffer_rsrc_t;

#define CPOL_SYS 17
#define CPOL_SYS_VOL (17 | (1u << 31))
static constexpr uint32_t MAX_H = 128;
// Peer inbox: 6 planes (3 slots x 2 stages for AR, or 3 slots x 1 stage for RS)
// Each plane: 8 senders x MAX_H rows x 2048 bytes (for AR, 1024 B/slice * 2? Wait:
// AR uses 8 slices x 1024 B = 8192 B/row -> each sender owns 1 slice = 2048 B/row?
// No: 8192 BF16 = 16384 B/row -> 1/8 slice = 2048 B/row = 128 uint4/row!).
// For RS: each peer sends full 16384 B/row for H rows (max H=64 -> 64 * 16384 = 1 MiB per peer).
static constexpr uint32_t AR_PLANE = 8u * MAX_H * 2048u;  // 2 MiB
static constexpr uint32_t AR_FAIL = 6u * AR_PLANE;
static constexpr uint32_t RS_SLOT_BYTES = 8u * 64u * 16384u;  // 8 MiB per slot (3 slots = 24 MiB)
static constexpr uint32_t RS_FAIL = 3u * RS_SLOT_BYTES;

struct Peers8 { uint8_t* p[8]; };

struct DraftTransArgs {
    const uint4* partial;     // [M, 8192] bf16
    const uint16_t* d1;       // [H, 2, 512] bf16
    const uint4* base1;       // [2, 8192] bf16
    const uint4* residual;    // [H, 8192] bf16
    const uint4* norm_w;      // [8192] bf16
    uint4* red_buf;           // [H, 8192] bf16 scratch (for tap-1 neighbor read)
    uint4* res_out;           // [H, 8192] bf16
    uint4* x_norm;            // [H, 8192] bf16
    const u32x4* w_kp;        // [2048, 8192] bf16 or nullptr (last sublayer)
    float* kp_out;            // [8, H, 2048] fp32 or nullptr
    Peers8 peers;             // 8 peer inbox bases
    uint32_t* slot_phase;     // [MAX_H] per-row 3-slot phase
    uint32_t* red_phase;      // [MAX_H] per-row reduction-done epoch
    uint32_t* ready_phase;    // [256 + 32 * 128] producer/consumer epochs
    uint32_t rank;
    float eps;
    uint64_t deadline_ticks;
};
static_assert(sizeof(DraftTransArgs) == 184);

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
__device__ __forceinline__ float bf2f(uint32_t b16) { return __uint_as_float(b16 << 16); }
__device__ __forceinline__ uint32_t pk_bf16(float a, float b) {
    uint32_t r;
    asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
    out[0] = bf2f(v.x & 0xffffu); out[1] = bf2f(v.x >> 16);
    out[2] = bf2f(v.y & 0xffffu); out[3] = bf2f(v.y >> 16);
    out[4] = bf2f(v.z & 0xffffu); out[5] = bf2f(v.z >> 16);
    out[6] = bf2f(v.w & 0xffffu); out[7] = bf2f(v.w >> 16);
}
__device__ __forceinline__ uint4 pack_bf16x8(const float v[8]) {
    return make_uint4(pk_bf16(v[0], v[1]), pk_bf16(v[2], v[3]), pk_bf16(v[4], v[5]), pk_bf16(v[6], v[7]));
}
__device__ __forceinline__ uint32_t missing_halves(uint32_t w) {
    uint32_t x = ~w;
    return ~(((x & 0x7fff7fffu) + 0x7fff7fffu) | x) & 0x80008000u;
}
__device__ __forceinline__ uint4 canonical_bf16(uint4 u) {
    return make_uint4(u.x ^ missing_halves(u.x), u.y ^ missing_halves(u.y),
                      u.z ^ missing_halves(u.z), u.w ^ missing_halves(u.w));
}
__device__ __forceinline__ uint32_t missing_packet(uint4 p) {
    return missing_halves(p.x) | missing_halves(p.y) | missing_halves(p.z) | missing_halves(p.w);
}
__device__ __forceinline__ void check_wait(const DraftTransArgs& g, uint32_t fail_off, uint32_t& polls, uint64_t& start) {
    if ((++polls & 255u) == 0) {
        uint64_t now = __builtin_amdgcn_s_memrealtime();
        if (!start) start = now;
        if (bld_x4(make_rsrc(g.peers.p[g.rank]), fail_off).x != 0xffffffffu) __builtin_trap();
        if (now - start > g.deadline_ticks) {
            for (int p = 0; p < 8; ++p)
                bst_x4(make_rsrc(g.peers.p[p]), fail_off, make_uint4(0, 0, 0, 0));
            __threadfence_system();
            __builtin_trap();
        }
    }
}
__device__ __forceinline__ void read_pair(const DraftTransArgs& g, uint32_t fail_off, const uint8_t* local, uint32_t off, uint32_t stride, uint4& a, uint4& b) {
    uint32_t polls = 0;
    uint64_t start = 0;
    rsrc_t base = make_rsrc(local);
    for (;;) {
        a = bld_x4(base, off);
        b = bld_x4(base, off + stride);
        if (!(missing_packet(a) | missing_packet(b))) return;
        check_wait(g, fail_off, polls, start);
    }
}
__device__ __forceinline__ float wavsum(float v) {
#pragma unroll
    for (int d = 8; d; d >>= 1) v += __shfl_xor(v, d);
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 32);
    return v;
}

// Stage 1+2 AR for row b (512 threads = 8 waves, 16 BF16 per thread).
// Returns reduced (a, b) for logical thread = peer * 64 + lane (group = thread).
__device__ __forceinline__ void draft_ar_row(const DraftTransArgs& g, int row, int& grp, uint4& out0, uint4& out1) {
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int peer = (wave + (int)g.rank + row) & 7;
    grp = peer * 64 + lane;
    const int offs = row * 1024 + grp * 2;
    const uint32_t slot = g.slot_phase[row], prev = (slot + 2u) % 3u;
    const uint32_t line = (uint32_t)row * 2048u + (uint32_t)lane * 16u;
    const uint32_t src = (uint32_t)peer * MAX_H * 2048u + line;
    const uint32_t dst = g.rank * MAX_H * 2048u + line;
    uint8_t* local = g.peers.p[g.rank];
    uint8_t* remote = g.peers.p[peer];
    uint4 a = canonical_bf16(g.partial[offs]);
    uint4 b = canonical_bf16(g.partial[offs + 1]);
    __shared__ uint4 inbox[2][8][64];
    if (peer != (int)g.rank) {
        bst_x4(make_rsrc(remote), slot * AR_PLANE + dst, a);
        bst_x4(make_rsrc(remote), slot * AR_PLANE + dst + 1024u, b);
        read_pair(g, AR_FAIL, local, slot * AR_PLANE + src, 1024u, a, b);
    }
    inbox[0][peer][lane] = a;
    inbox[1][peer][lane] = b;
    __syncthreads();
    if (threadIdx.x == 0) g.slot_phase[row] = (slot + 1u) % 3u;
    float sums[2][8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float tmp[8];
            unpack_bf16x8(inbox[h][p][lane], tmp);
#pragma unroll
            for (int i = 0; i < 8; ++i) sums[h][i] = (p == 0 ? tmp[i] : sums[h][i] + tmp[i]);
        }
    }
    a = canonical_bf16(pack_bf16x8(sums[0]));
    b = canonical_bf16(pack_bf16x8(sums[1]));
    if (peer != (int)g.rank) {
        bst_x4(make_rsrc(remote), (slot + 3u) * AR_PLANE + dst, a);
        bst_x4(make_rsrc(remote), (slot + 3u) * AR_PLANE + dst + 1024u, b);
        const uint4 empty = make_uint4(~0u, ~0u, ~0u, ~0u);
        bst_x4(make_rsrc(local), prev * AR_PLANE + src, empty);
        bst_x4(make_rsrc(local), prev * AR_PLANE + src + 1024u, empty);
        read_pair(g, AR_FAIL, local, (slot + 3u) * AR_PLANE + src, 1024u, a, b);
        bst_x4(make_rsrc(local), (prev + 3u) * AR_PLANE + src, empty);
        bst_x4(make_rsrc(local), (prev + 3u) * AR_PLANE + src + 1024u, empty);
    }
    out0 = a;
    out1 = b;
}

// 1-stage push reduce-scatter for owned row `row` (0..H-1): each rank pushes its
// 7 non-local rows (dest*H + row) directly to peers[dest] at [slot][rank][row],
// then sums the 8 contributions in exact rank order 0..7.
template<int H>
__device__ __forceinline__ void draft_rs_row(const DraftTransArgs& g, int row, int& grp, uint4& out0, uint4& out1) {
    const int t = threadIdx.x;
    grp = t;
    const uint32_t slot = g.slot_phase[row], prev = (slot + 2u) % 3u;
    const uint32_t off0 = (uint32_t)(t * 2) * 16u;
    const uint32_t off1 = off0 + 16u;
    uint8_t* local = g.peers.p[g.rank];
    const uint4 empty = make_uint4(~0u, ~0u, ~0u, ~0u);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int dest = ((int)g.rank + row + j) & 7;
        if (dest == (int)g.rank) continue;
        const int src_row = dest * H + row;
        const uint4 a = canonical_bf16(g.partial[src_row * 1024 + t * 2]);
        const uint4 b = canonical_bf16(g.partial[src_row * 1024 + t * 2 + 1]);
        const uint32_t dst_off = slot * RS_SLOT_BYTES + (g.rank * 64u + (uint32_t)row) * 16384u;
        rsrc_t dr = make_rsrc(g.peers.p[dest]);
        bst_x4(dr, dst_off + off0, a);
        bst_x4(dr, dst_off + off1, b);
    }
    float acc0[8], acc1[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        uint4 a, b;
        if (p == (int)g.rank) {
            const int lrow = p * H + row;
            a = g.partial[lrow * 1024 + t * 2];
            b = g.partial[lrow * 1024 + t * 2 + 1];
        } else {
            const uint32_t src_off = slot * RS_SLOT_BYTES + ((uint32_t)p * 64u + (uint32_t)row) * 16384u;
            read_pair(g, RS_FAIL, local, src_off + off0, 16u, a, b);
            const uint32_t clr_off = prev * RS_SLOT_BYTES + ((uint32_t)p * 64u + (uint32_t)row) * 16384u;
            rsrc_t lr = make_rsrc(local);
            bst_x4(lr, clr_off + off0, empty);
            bst_x4(lr, clr_off + off1, empty);
        }
        float t0[8], t1[8];
        unpack_bf16x8(a, t0);
        unpack_bf16x8(b, t1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] = (p == 0 ? t0[i] : acc0[i] + t0[i]);
            acc1[i] = (p == 0 ? t1[i] : acc1[i] + t1[i]);
        }
    }
    __syncthreads();
    if (t == 0) g.slot_phase[row] = (slot + 1u) % 3u;
    out0 = pack_bf16x8(acc0);
    out1 = pack_bf16x8(acc1);
}

template<int H, bool SHARDED>
__device__ __forceinline__ void draft_transition_impl(const DraftTransArgs& a) {
    static_assert(H == 32 || H == 64 || H == 128);
    constexpr uint32_t FAIL_OFF = SHARDED ? RS_FAIL : AR_FAIL;
    const int b = blockIdx.x, t = threadIdx.x;
    __shared__ uint32_t epoch;
    if (t == 0) epoch = ++a.ready_phase[b];
    __syncthreads();

    if (b < H) {
        int grp;
        uint4 cur0, cur1;
        if constexpr (SHARDED) draft_rs_row<H>(a, b, grp, cur0, cur1);
        else draft_ar_row(a, b, grp, cur0, cur1);

        // Publish reduced row to red_buf for tap-1 neighbor (if b%8 < 7) and await b-1 (if b%8 > 0).
        const rsrc_t rbuf = make_rsrc(a.red_buf);
        if ((b & 7) < 7) {
            __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(u32x4, cur0), rbuf, (b * 1024 + grp * 2) * 16, 0, 16);
            __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(u32x4, cur1), rbuf, (b * 1024 + grp * 2 + 1) * 16, 0, 16);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __syncthreads();
            if (t == 0)
                __hip_atomic_store(a.red_phase + b, epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        uint4 prev0 = make_uint4(0, 0, 0, 0), prev1 = make_uint4(0, 0, 0, 0);
        if ((b & 7) > 0) {
            if (t == 0) {
                uint32_t polls = 0;
                uint64_t start = 0;
                while (__hip_atomic_load(a.red_phase + (b - 1), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != epoch)
                    check_wait(a, FAIL_OFF, polls, start);
            }
            __syncthreads();
            u32x4 p0 = __builtin_amdgcn_raw_buffer_load_b128(rbuf, ((b - 1) * 1024 + grp * 2) * 16, 0, 16);
            u32x4 p1 = __builtin_amdgcn_raw_buffer_load_b128(rbuf, ((b - 1) * 1024 + grp * 2 + 1) * 16, 0, 16);
            prev0 = make_uint4(p0[0], p0[1], p0[2], p0[3]);
            prev1 = make_uint4(p1[0], p1[1], p1[2], p1[3]);
        }

        // Exact conv_finish_add_rmsnorm: 1 group (16 channels) per thread!
        const float d0 = bf2f(a.d1[b * 1024 + grp]);
        const float d1 = bf2f(a.d1[b * 1024 + 512 + grp]);
        float c0[8], c1[8], p0[8], p1[8], b00[8], b01[8], b10[8], b11[8], r0[8], r1[8], nw0[8], nw1[8];
        unpack_bf16x8(cur0, c0); unpack_bf16x8(cur1, c1);
        unpack_bf16x8(a.base1[grp * 2], b00); unpack_bf16x8(a.base1[grp * 2 + 1], b01);
        unpack_bf16x8(a.residual[b * 1024 + grp * 2], r0); unpack_bf16x8(a.residual[b * 1024 + grp * 2 + 1], r1);
        unpack_bf16x8(a.norm_w[grp * 2], nw0); unpack_bf16x8(a.norm_w[grp * 2 + 1], nw1);
        if ((b & 7) > 0) {
            unpack_bf16x8(prev0, p0); unpack_bf16x8(prev1, p1);
            unpack_bf16x8(a.base1[1024 + grp * 2], b10); unpack_bf16x8(a.base1[1024 + grp * 2 + 1], b11);
        }
        float s0[8], s1[8], ss = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float v0 = (b00[k] + d0) * c0[k];
            float v1 = (b01[k] + d0) * c1[k];
            if ((b & 7) > 0) {
                v0 += (b10[k] + d1) * p0[k];
                v1 += (b11[k] + d1) * p1[k];
            }
            s0[k] = float(__bf16(v0)) + r0[k];
            s1[k] = float(__bf16(v1)) + r1[k];
            ss += s0[k] * s0[k] + s1[k] * s1[k];
        }
        a.res_out[b * 1024 + grp * 2] = pack_bf16x8(s0);
        a.res_out[b * 1024 + grp * 2 + 1] = pack_bf16x8(s1);
        ss = wavsum(ss);
        __shared__ float wsums[8];
        if ((t & 63) == 0) wsums[t >> 6] = ss;
        __syncthreads();
        float tot = (wsums[0] + wsums[4]) + (wsums[1] + wsums[5]) + (wsums[2] + wsums[6]) + (wsums[3] + wsums[7]);
        float rstd = __builtin_amdgcn_rsqf(tot * (1.f / 8192.f) + a.eps);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s0[k] = s0[k] * rstd * nw0[k];
            s1[k] = s1[k] * rstd * nw1[k];
        }
        const rsrc_t xbuf = make_rsrc(a.x_norm);
        __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(u32x4, pack_bf16x8(s0)), xbuf, (b * 1024 + grp * 2) * 16, 0, 16);
        __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(u32x4, pack_bf16x8(s1)), xbuf, (b * 1024 + grp * 2 + 1) * 16, 0, 16);
        if (a.w_kp != nullptr) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __syncthreads();
            if (t < 32)
                __hip_atomic_store(a.ready_phase + 256 + t * 128 + b, epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        return;
    }

    // 128 consumer CTAs: 16 N-tiles (128 cols/CTA = 8 waves x 16 cols) x 8 K-splits (1024 BF16 each).
    if (a.w_kp == nullptr) return;
    const int id = b - H;
    const int k0 = id & 7;
    const int ng = id >> 3;
    const int wave = t >> 6, lane = t & 63, q = lane >> 4, r = lane & 15;
    const int col = (ng * 8 + wave) * 16 + r;
    u32x4 hold[32];
#pragma unroll
    for (int j = 0; j < 32; ++j)
        hold[j] = __builtin_nontemporal_load(a.w_kp + (size_t)col * 1024 + k0 * 128 + q + j * 4);
    __builtin_amdgcn_sched_barrier(0);
    __syncthreads();

    if (t < H) {
        uint32_t polls = 0;
        uint64_t start = 0;
        const uint32_t* word = a.ready_phase + 256 + (b & 31) * 128 + t;
        while (__hip_atomic_load(word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != epoch)
            check_wait(a, FAIL_OFF, polls, start);
    }
    __syncthreads();

    constexpr int CHUNK = H == 32 ? 32 : 64;
    __shared__ __align__(16) u32x4 x_sm[CHUNK * 128];
    const rsrc_t xbuf = make_rsrc(a.x_norm);
    for (int base = 0; base < H; base += CHUNK) {
        if (base) __syncthreads();
#pragma unroll
        for (int j = 0; j < CHUNK / 4; ++j) {
            int row = j * 4 + (t >> 7), off = t & 127;
            x_sm[row * 128 + (off ^ (row & 15))] = __builtin_amdgcn_raw_buffer_load_b128(
                xbuf, 16 * ((base + row) * 1024 + k0 * 128 + off), 0, 16);
        }
        __syncthreads();
        f32x4 acc[CHUNK / 16] = {};
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            b8 w = __builtin_bit_cast(b8, hold[k]);
#pragma unroll
            for (int j = 0; j < CHUNK / 16; ++j) {
                b8 act = __builtin_bit_cast(b8, x_sm[(16 * j + r) * 128 + ((4 * k + q) ^ r)]);
                acc[j] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(act, w, acc[j], 0, 0, 0);
            }
        }
#pragma unroll
        for (int j = 0; j < CHUNK / 16; ++j) {
#pragma unroll
            for (int z = 0; z < 4; ++z)
                a.kp_out[((size_t)k0 * H + base + 16 * j + 4 * q + z) * 2048 + col] = acc[j][z];
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void muse_draft_ar_kp32(DraftTransArgs a) { draft_transition_impl<32, false>(a); }
extern "C" __global__ __launch_bounds__(512, 1) void muse_draft_ar_kp64(DraftTransArgs a) { draft_transition_impl<64, false>(a); }
