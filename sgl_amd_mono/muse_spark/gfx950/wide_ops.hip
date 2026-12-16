// SPDX-License-Identifier: Apache-2.0
// TP8 verification: gather the sharded router outputs; then apply the
// FFN boundary to each rank's token rows and produce the next BF16 input.
#include <hip/hip_runtime.h>
#include <cstdint>

static constexpr float INV_HID = 1.0f / 8192.0f;
static constexpr float RMS_EPS = 1e-5f;
static constexpr float POST_EPS = 1e-8f;
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef __amdgpu_buffer_rsrc_t rsrc_t;

#define CPOL_SYS 17
#define CPOL_SYS_VOL (17 | (1u << 31))
struct Peers8 { uint8_t* p[8]; };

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
#include "wide_kernels/post_qkv.h"

// TP8 token shards. The local producer writes uncached IPC memory on this
// stream. Every block publishes its completion to its peer(s) before reading.
// Each of the 60 interior layers alternates banks, so the next all-rank
// rendezvous is complete before a producer can reuse its previous bank.
// This also holds across graph boundaries and changes of batch width.
static constexpr uint32_t SHARD_STRIDE = 64 * (2048 + 128 + 8 * 64);
static constexpr uint32_t SHARD_READY = 2 * SHARD_STRIDE;
static constexpr uint32_t FFN_SLOT = 65;
static constexpr uint32_t SHARD_FAILURE = SHARD_READY + (FFN_SLOT + 64) * 128;
static constexpr uint32_t FFN_START = SHARD_FAILURE + 128;
static constexpr uint32_t FFN_PLANE = 512 * 8192 * 2;

struct ShardPeers {
    Peers8 peers;
    uint32_t* phase;
    uint32_t rank;
    uint32_t bank;
    uint64_t limit;
};
static_assert(sizeof(ShardPeers) == 88, "unexpected peer descriptor");

__device__ __forceinline__ void check_wait(const ShardPeers& g, uint32_t& checks, uint64_t& start) {
    if ((++checks & 255u) == 0) {
        const uint64_t now = __builtin_amdgcn_s_memrealtime();
        if (!start) start = now;
        auto* fail = (uint32_t*)(g.peers.p[g.rank] + SHARD_FAILURE);
        if (__hip_atomic_load(fail, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) __builtin_trap();
        if (now - start > g.limit) {
            for (int d = 0; d < 8; ++d) {
                auto* dest = (uint32_t*)(g.peers.p[d] + SHARD_FAILURE);
                __hip_atomic_store(dest, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            __threadfence_system();
            __builtin_trap();
        }
    }
}

__device__ __forceinline__ void shard_wait(const ShardPeers& g, int peer, int slot, uint32_t epoch) {
    uint32_t offset = SHARD_READY + slot * 128;
    // Previous-kernel producers have completed on this stream. A producer
    // in the same launch drains its stores and synchronizes the CTA first.
    // Each sender owns one 16-byte slot in the uncached IPC line. Only the
    // first dword counts; no atomicity across the four words is required.
    const rsrc_t mine = make_rsrc(g.peers.p[g.rank]);
    asm volatile("" ::: "memory");
    bst_x4(make_rsrc(g.peers.p[peer]), offset + g.rank * 16, make_uint4(epoch, epoch, epoch, epoch));
    unsigned checks = 0;
    uint64_t start = 0;
    while (int(bld_x4(mine, offset + peer * 16).x - epoch) < 0) {
        check_wait(g, checks, start);
    }
    asm volatile("" ::: "memory");
}

// Block 0 of the gather always meets all ranks, including ranks with no
// expert assignments. Other copy blocks match one symmetric XOR partner.
__device__ __forceinline__ void shard_ready(const ShardPeers& g, int partner) {
    int tid = threadIdx.x;
    if (tid < 8) {
        int slot = blockIdx.x;
        uint32_t epoch = __shfl(tid == 0 ? g.phase[slot] + 1u : 0u, 0);
        if (tid == 0) g.phase[slot] = epoch;
        const bool all = blockIdx.x == 0;
        const int src = all ? tid : partner;
        if ((all || tid == 0) && src != g.rank) shard_wait(g, src, slot, epoch);
    }
    __syncthreads();
}

__device__ __forceinline__ uint4 shard_load(const uint4* p) {
    u32x4 v = __builtin_nontemporal_load((const u32x4*)p);
    return make_uint4(v[0], v[1], v[2], v[3]);
}

struct ShardRouteArgs {
    ShardPeers group;
    uint4 *q, *scales, *ids, *scores;
    int *sid, *eid;
    int rows, bm, nb, start;
};
static_assert(sizeof(ShardRouteArgs) == 152, "unexpected sharded route layout");

extern "C" __global__ __launch_bounds__(1024) void muse_wide_shard_routes(ShardRouteArgs a) {
    const auto& g = a.group;
    const int b = blockIdx.x, t = threadIdx.x, h = a.rows / 8;
    const int peer = g.rank ^ ((b - 1) & 7);
    const int base = g.bank * SHARD_STRIDE;
    shard_ready(g, peer);
    if (b) {
        // One block copies eight 2048-byte MXFP4 rows and 128-byte E8M0 scales.
        const int j = ((b - 1) >> 3) * 8, dst = peer * h + j;
        const uint4* src = (const uint4*)(g.peers.p[peer] + base);
        const uint4 v = shard_load(src + j * 128 + t);
        if (t < 64) a.scales[dst * 8 + t] = shard_load(src + h * 128 + j * 8 + t);
        a.q[dst * 128 + t] = v;
        return;
    }
    // Four IDs per thread. Only the order of computation within an expert
    // varies; both GEMMs scatter by the original slot and the weighted sum
    // still consumes slots and ranks in their original order.
    __shared__ int counts[32], bases[32];
    __shared__ int used;
    if (t < 32) counts[t] = 0;
    __syncthreads();
    int id[4], offset[4];
    if (t < 2 * a.rows) {
        // Block 0 has met all producers. The two route planes are now
        // local, in rank order, following h packed rows and their scales.
        const uint4* src = (const uint4*)(g.peers.p[g.rank] + base) + h * 136;
        uint4 ids = shard_load(src + t);
        uint4 scores = shard_load(src + 16 * h + t);
        a.ids[t] = ids;
        a.scores[t] = scores;
        const unsigned batch_ids[4] = {ids.x, ids.y, ids.z, ids.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int e = int(batch_ids[k]) - a.start;
            id[k] = e;
            if (uint32_t(e) < 32) offset[k] = atomicAdd(&counts[e], 1);
        }
    }
    __syncthreads();
    if (t < 32) {
        const int blocks = (counts[t] + a.bm - 1) / a.bm;
        int total = blocks;
#pragma unroll
        for (int i = 1; i < 32; i <<= 1) {
            int delta = __shfl_up(total, i, 32);
            if (t >= i) total += delta;
        }
        bases[t] = (total - blocks) * a.bm;
        if (t == 31) used = total;
        for (int i = total - blocks; i < total; ++i) a.eid[i] = t;
    }
    __syncthreads();
    if (t >= used && t < a.nb) a.eid[t] = -1;
    const int e = t >> 5, ct = counts[e];
    const int end = ((ct + a.bm - 1) / a.bm) * a.bm;
    for (int j = ct + (t & 31); j < end; j += 32) a.sid[bases[e] + j] = a.rows * 8;
    if (t < 2 * a.rows) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int ex = id[k];
            if (uint32_t(ex) < 32) a.sid[bases[ex] + offset[k]] = t * 4 + k;
        }
    }
}

// A CTA owns one normalized BF16 row. All peers write disjoint rows in
// the next attention input; a row is visible only after all waves finish.
// Two banks alternate across the 60 interior layers.
template<int MODE>
__device__ __forceinline__ void write_hidden(const ShardPeers& g, int h, int col, uint4 x) {
    int row = blockIdx.x, tid = threadIdx.x;
    int start = FFN_START + g.bank * FFN_PLANE;
    int slot = (g.rank * h + row) * 1024 + col;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        // Eight-row groups and wave pairs share the same rotation
        // when each rank sends a full 64-row shard.
        int turn = MODE == 3 ? row / 8 + tid / 128 : row + (MODE == 2 ? tid / 64 : 0);
        int peer = (j + g.rank + turn) & 7;
        reinterpret_cast<uint4*>(g.peers.p[peer] + start)[slot] = x;
    }
}

__device__ __forceinline__ void sync_hidden(const ShardPeers& g) {
    int tid = threadIdx.x;
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (tid < 8) {
        int index = FFN_SLOT + blockIdx.x;
        uint32_t ep = __shfl(tid == 0 ? g.phase[index] + 1u : 0u, 0);
        if (tid == 0) g.phase[index] = ep;
        if (tid != g.rank) shard_wait(g, tid, index, ep);
    }
}

template<bool PRE_NORM_BF16, bool BF16_IN, int MODE = 0, bool SCALED = true>
__device__ __forceinline__ void boundary(const BoundaryArgs& a, const ShardPeers* peers = nullptr) {
    const int row = blockIdx.x;
    if (row >= a.M) return;
    // Permute whole waves only. Each wave still stores its original
    // partial in the same slot of the two row-normalization trees.
    int tid = threadIdx.x;
    if constexpr (MODE == 1 || MODE == 3)
        tid ^= ((row + 3 * peers->rank) * 64) & 1023;
    const int wave = tid >> 6, lane = tid & 63;
    __shared__ __align__(16) float smem[32];

    const size_t r_f4 = (size_t)row * 2048 + tid * 2;
    float u[8];
    if constexpr (BF16_IN) {
        u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(
            make_rsrc(a.p_unp), ((uint32_t)row * 1024u + (uint32_t)tid) * 16u, 0, 16);
        unpack_bf16x8(make_uint4(v[0], v[1], v[2], v[3]), u);
    } else {
        const size_t sk_f4 = (size_t)a.M * 2048;
        const float4* p0 = (const float4*)a.p_unp + r_f4;
        const float4* p1 = p0 + sk_f4;
        if constexpr (SCALED) {
            const float xsc = a.xs[row];
            float4 w0 = ((const float4*)a.ws)[tid * 2 + 0];
            float4 w1 = ((const float4*)a.ws)[tid * 2 + 1];
            u[0] = (p0[0].x + p1[0].x) * xsc * w0.x; u[1] = (p0[0].y + p1[0].y) * xsc * w0.y;
            u[2] = (p0[0].z + p1[0].z) * xsc * w0.z; u[3] = (p0[0].w + p1[0].w) * xsc * w0.w;
            u[4] = (p0[1].x + p1[1].x) * xsc * w1.x; u[5] = (p0[1].y + p1[1].y) * xsc * w1.y;
            u[6] = (p0[1].z + p1[1].z) * xsc * w1.z; u[7] = (p0[1].w + p1[1].w) * xsc * w1.w;
        } else {
            u[0] = p0[0].x + p1[0].x; u[1] = p0[0].y + p1[0].y;
            u[2] = p0[0].z + p1[0].z; u[3] = p0[0].w + p1[0].w;
            u[4] = p0[1].x + p1[1].x; u[5] = p0[1].y + p1[1].y;
            u[6] = p0[1].z + p1[1].z; u[7] = p0[1].w + p1[1].w;
        }
        round_bf16x8_inplace(u);
    }

    float pw[8];
    unpack_bf16x8(a.post_w[tid], pw);
#pragma unroll
    for (int k = 0; k < 8; ++k) u[k] *= pw[k];
    round_bf16x8_inplace(u);

    float ss1 = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss1 += u[k] * u[k];
    ss1 = dpp_warp_sum64(ss1);
    if (lane == 63) smem[wave] = ss1;

    float4 st0 = ((const float4*)a.stream)[r_f4 + 0];
    float4 st1 = ((const float4*)a.stream)[r_f4 + 1];
    float4 al0 = ((const float4*)a.alpha)[tid * 2 + 0];
    float4 al1 = ((const float4*)a.alpha)[tid * 2 + 1];
    float4 bt0 = ((const float4*)a.beta)[tid * 2 + 0];
    float4 bt1 = ((const float4*)a.beta)[tid * 2 + 1];
    uint4 nw_raw = a.next_w[tid];
    __syncthreads();

    const float4* s4 = (const float4*)smem;
    float4 q0 = s4[0], q1 = s4[1], q2 = s4[2], q3 = s4[3];
    float tot1 = ((q0.x+q0.y)+(q0.z+q0.w)) + ((q1.x+q1.y)+(q1.z+q1.w)) + ((q2.x+q2.y)+(q2.z+q2.w)) + ((q3.x+q3.y)+(q3.z+q3.w));
    float rstd1 = 1.0f / __builtin_amdgcn_sqrtf(tot1 * INV_HID + POST_EPS);
#pragma unroll
    for (int k = 0; k < 8; ++k) u[k] *= rstd1;
    round_bf16x8_inplace(u);

    float ns[8] = {
        al0.x*st0.x + bt0.x*u[0], al0.y*st0.y + bt0.y*u[1], al0.z*st0.z + bt0.z*u[2], al0.w*st0.w + bt0.w*u[3],
        al1.x*st1.x + bt1.x*u[4], al1.y*st1.y + bt1.y*u[5], al1.z*st1.z + bt1.z*u[6], al1.w*st1.w + bt1.w*u[7]
    };
    ((float4*)a.stream)[r_f4 + 0] = make_float4(ns[0], ns[1], ns[2], ns[3]);
    ((float4*)a.stream)[r_f4 + 1] = make_float4(ns[4], ns[5], ns[6], ns[7]);

    if (a.aux_out != nullptr) {
        a.aux_out[(size_t)row * a.aux_stride_u4 + tid] = pack_bf16x8(ns);
    }
    if constexpr (PRE_NORM_BF16) round_bf16x8_inplace(ns);

    float nw[8];
    unpack_bf16x8(nw_raw, nw);
    float ss2 = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        ss2 += ns[k] * ns[k];
    }
    ss2 = dpp_warp_sum64(ss2);
    if (lane == 63) smem[16 + wave] = ss2;
    __syncthreads();

    float4 u0 = s4[4], u1 = s4[5], u2 = s4[6], u3 = s4[7];
    float tot2 = ((u0.x+u0.y)+(u0.z+u0.w)) + ((u1.x+u1.y)+(u1.z+u1.w)) + ((u2.x+u2.y)+(u2.z+u2.w)) + ((u3.x+u3.y)+(u3.z+u3.w));
    float rstd2 = 1.0f / __builtin_amdgcn_sqrtf(tot2 * INV_HID + RMS_EPS);
#pragma unroll
    for (int k = 0; k < 8; ++k) ns[k] = (ns[k] * rstd2) * nw[k];

    const size_t r_u4 = (size_t)row * 1024 + tid;
    if constexpr (MODE) {
        write_hidden<MODE>(*peers, a.M, tid, pack_bf16x8(ns));
        sync_hidden(*peers);
    }
    else a.out_next[r_u4] = pack_bf16x8(ns);
}

// The final norm sees a BF16 residual. Between layers only the output
// rounds to BF16; the residual stream stays in FP32.
#define BOUNDARY(NAME, LAST, BF16_IN, SCALED) \
    extern "C" __global__ __launch_bounds__(1024, 1) void NAME(BoundaryArgs a) { \
        boundary<LAST, BF16_IN, 0, SCALED>(a); \
    }
BOUNDARY(muse_wide_split, false, false, true)
BOUNDARY(muse_wide_split_last, true, false, true)
BOUNDARY(muse_wide_split_bf16, false, false, false)
BOUNDARY(muse_wide_split_bf16_last, true, false, false)
BOUNDARY(muse_wide_bf16, false, true, true)
BOUNDARY(muse_wide_bf16_last, true, true, true)
#undef BOUNDARY

struct SendArgs { BoundaryArgs bnd; ShardPeers group; };
static_assert(sizeof(SendArgs) == 176, "unexpected FFN exchange layout");
#define SEND(NAME, BF16_IN, MODE, SCALED) \
  extern "C" __global__ __launch_bounds__(1024,1) void NAME(SendArgs args) { \
    boundary<false, BF16_IN, MODE, SCALED>(args.bnd, &args.group); \
  }
SEND(muse_wide_send_split, false, 1, true)
SEND(muse_wide_send_split_bf16, false, 1, false)
SEND(muse_wide_send_split_bf16_512, false, 3, false)
SEND(muse_wide_send_bf16, true, 2, true)
SEND(muse_wide_send_bf16_512, true, 3, true)
#undef SEND

// The BF16 output projection and its activation retain the reference
// rank order, squared-sum tree, FP32 residual and two BF16 round trips.
// Only the original pooler consumes the per-row E4M3 output below.
struct NormArgs {
    const uint4 *branch;
    const float *stream;
    const float *alpha;
    const float *beta;
    const uint4 *pre;
    float *new_stream;
    uint4 *output;
    uint4 *low;
    float *scale;
};
using Vec16 = float __attribute__((ext_vector_type(16)));
__device__ __forceinline__ float wavsum(float v) {
#pragma unroll
    for (int d=8;d;d>>=1)v+=__shfl_xor(v,d);
    v+=__shfl_xor(v,16);
    v+=__shfl_xor(v,32);
    return v;
}
__device__ __forceinline__ float squares(float *x,float *lds,int index) {
    float pp[2];
#pragma unroll
    for (int d=0;d<2;d++){
        float t[4];
#pragma unroll
        for(int j=0;j<4;j++){
            float a=x[d+4*j], b=x[d+4*j+2];
            t[j]=fmaf(a,a,b*b);
        }
        pp[d]=(t[0]+t[1])+(t[2]+t[3]);
    }
    float sum=wavsum(pp[0]+pp[1]);
    if ((threadIdx.x&63)==0)lds[index]=sum;
    __syncthreads();
    float e[4];
#pragma unroll
    for(int k=0;k<4;k++)e[k]=lds[k]+lds[k+4];
    return (e[0]+e[2])+(e[1]+e[3]);
}
__device__ __forceinline__ uint4 pack_fp8_16(const float *v,float scale){
    u32x4 r;
#pragma unroll
    for (int i=0;i<4;i++){
        auto a=__builtin_amdgcn_cvt_pk_fp8_f32(v[4*i]/scale,v[4*i+1]/scale,0u,false);
        r[i]=__builtin_amdgcn_cvt_pk_fp8_f32(v[4*i+2]/scale,v[4*i+3]/scale,a,true);
    }
    return make_uint4(r[0],r[1],r[2],r[3]);
}
__device__ __forceinline__ void output_norm(const NormArgs& a, int lane, uint4 x0,uint4 x1) {
    __shared__ float lds[24];
    const int row=blockIdx.x, off=row*8192+lane*16;
    auto w0=a.pre[lane*2], w1=a.pre[lane*2+1];
    Vec16 u=*(const Vec16*)(a.stream+off);
    Vec16 al=*(const Vec16*)(a.alpha+lane*16);
    Vec16 be=*(const Vec16*)(a.beta+lane*16);
    float x[16], w[16];
    unpack_bf16x8(x0,x);unpack_bf16x8(x1,x+8);
    unpack_bf16x8(w0,w);unpack_bf16x8(w1,w+8);
    float s1=squares(x,lds,lane/64);
    float inv=__builtin_amdgcn_rsqf(fmaf(s1,INV_HID,POST_EPS));
#pragma unroll
    for(int j=0;j<16;++j)x[j]=float(__bf16(x[j]*inv));

#pragma unroll
    for(int j=0;j<16;++j)x[j]=fmaf(u[j],al[j],x[j]*be[j]);
    __builtin_memcpy(a.new_stream+off,x,64);
    float s2=squares(x,lds+8,lane/64);
    inv=__builtin_amdgcn_rsqf(fmaf(s2,INV_HID,RMS_EPS));
    float mx=1e-20f;
#pragma unroll
    for(int j=0;j<16;++j){x[j]=x[j]*inv*w[j];mx=fmaxf(mx,fabsf(x[j]));}
    __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(u32x4,pack_bf16x8(x)),make_rsrc(a.output),(off/8)*16,0,16);
    __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(u32x4,pack_bf16x8(x+8)),make_rsrc(a.output),(off/8+1)*16,0,16);
#pragma unroll
    for(int d=1;d<64;d*=2)mx=fmaxf(mx,__shfl_xor(mx,d));
    if((threadIdx.x&63)==0)lds[16+lane/64]=mx;
    __syncthreads();
#pragma unroll
    for(int i=0;i<8;i++)mx=fmaxf(mx,lds[16+i]);
    float scale=mx/448.f;
    if(!threadIdx.x)a.scale[row]=scale;
    __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(u32x4,pack_fp8_16(x,scale)),make_rsrc(a.low),off,0,16);
}
static constexpr uint32_t O_MAX_ROWS=64;
static constexpr uint32_t O_PLANE=8*O_MAX_ROWS*2048;
static constexpr uint32_t O_FAILURE=6*O_PLANE;
struct WaveOArgs {
    NormArgs bnd;
    Peers8 peers;
    uint32_t* phase;
    uint32_t rank;
    uint32_t pad;
    uint64_t deadline_ticks;
};
__device__ __forceinline__ void wave_o_write(uint8_t* dst, uint32_t off, uint4 packet) {
    bst_x4(make_rsrc(dst), off, packet);
}

__device__ __forceinline__ uint32_t missing_halves(uint32_t w) {
    // 0xffff is the empty BF16. Preserve both signs of zero.
    uint32_t x = ~w;
    return ~(((x & 0x7fff7fffu) + 0x7fff7fffu) | x) & 0x80008000u;
}

__device__ __forceinline__ uint4 canonical_bf16(uint4 u) {
    // Only the reserved NaN changes (to a positive NaN).
    return make_uint4(u.x ^ missing_halves(u.x), u.y ^ missing_halves(u.y),
                      u.z ^ missing_halves(u.z), u.w ^ missing_halves(u.w));
}

template<class Guard>
__device__ __forceinline__ void check_wait(const Guard &g, uint32_t& polls, uint64_t& start) {
        if ((++polls & 255u) == 0) {
            auto now = __builtin_amdgcn_s_memrealtime();
            if (!start) start = now;
            if (bld_x4(make_rsrc(g.peers.p[g.rank]), O_FAILURE).x != 0xffffffffu)
                __builtin_trap();
            if (now - start > g.deadline_ticks) {
                for (int p = 0; p < 8; ++p)
                    bst_x4(make_rsrc(g.peers.p[p]), O_FAILURE, make_uint4(0,0,0,0));
                __threadfence_system();
                __builtin_trap();
            }
        }
}
// Both 16-byte halves of a lane belong to the same rank and slot. Issue
// their system-scope loads together; neither may contain the reserved NaN.
__device__ __forceinline__ uint32_t missing_packet(uint4 p) {
    return missing_halves(p.x) | missing_halves(p.y) | missing_halves(p.z) | missing_halves(p.w);
}
__device__ __forceinline__ void read_pair(
    const WaveOArgs& g, const uint8_t* local, uint32_t off, uint4& a, uint4& b) {
    uint32_t polls=0;
    uint64_t start=0;
    auto base=make_rsrc(local);
    for (;;) {
        a=bld_x4(base,off);
        b=bld_x4(base,off+1024);
        if (!(missing_packet(a) | missing_packet(b))) return;
        check_wait(g,polls,start);
    }
}

__device__ __forceinline__ void fused_o(const WaveOArgs& g) {
    int row=blockIdx.x,wave=threadIdx.x/64,lane=threadIdx.x%64;
    int peer=(wave+g.rank+row)&7;
    int thread=peer*64+lane;
    int offs=row*1024+thread*2;
    uint32_t slot=g.phase[row],prev=(slot+2)%3;
    int line=row*2048+lane*16;
    int src=peer*O_MAX_ROWS*2048+line,dst=g.rank*O_MAX_ROWS*2048+line;
    auto* local=g.peers.p[g.rank];
    auto* remote=g.peers.p[peer];
    uint4 a=canonical_bf16(g.bnd.branch[offs]),b=canonical_bf16(g.bnd.branch[offs+1]);
    __shared__ uint4 inbox[2][8][64];
    if (peer!=g.rank){
        wave_o_write(remote,slot*O_PLANE+dst,a);
        wave_o_write(remote,slot*O_PLANE+dst+1024,b);
        read_pair(g,local,slot*O_PLANE+src,a,b);
    }
    inbox[0][peer][lane]=a;
    inbox[1][peer][lane]=b;
    __syncthreads();
    if(threadIdx.x==0)g.phase[row]=(slot+1)%3;
    float sums[2][8];
#pragma unroll
    for(int p=0;p<8;p++){
#pragma unroll
        for(int h=0;h<2;h++){
            float tmp[8];
            unpack_bf16x8(inbox[h][p][lane],tmp);
#pragma unroll
            for(int i=0;i<8;i++)sums[h][i]=(p==0?tmp[i]:sums[h][i]+tmp[i]);
        }
    }
    a=canonical_bf16(pack_bf16x8(sums[0]));
    b=canonical_bf16(pack_bf16x8(sums[1]));
    if (peer!=g.rank){
        wave_o_write(remote,(slot+3)*O_PLANE+dst,a);
        wave_o_write(remote,(slot+3)*O_PLANE+dst+1024,b);
        uint4 empty=make_uint4(~0u,~0u,~0u,~0u);
        wave_o_write(local,prev*O_PLANE+src,empty);
        wave_o_write(local,prev*O_PLANE+src+1024,empty);
        read_pair(g,local,(slot+3)*O_PLANE+src,a,b);
        wave_o_write(local,(prev+3)*O_PLANE+src,empty);
        wave_o_write(local,(prev+3)*O_PLANE+src+1024,empty);
    }
    output_norm(g.bnd,thread,a,b);
}

using float_vec4 = float __attribute__((ext_vector_type(4)));
using iv8 = int __attribute__((ext_vector_type(8)));
struct Front {
    WaveOArgs p;
    const u32x4 *wpool, *wgate;
    float *partial;
    uint32_t *seq;
    int *counts,*slots,*queue;
    int pitch, stride;
};
__device__ __forceinline__ iv8 glue(u32x4 a, u32x4 b){
    return __builtin_bit_cast(iv8, (u32x4[2]){a,b});
}
// A row has several ready-word replicas to spread readers across cache lines.
// A producer publishes only after *every* wave drained its device-scope writes.
// Producer words follow the readers' [0,256) epochs. Each width owns its array.
template<int COPIES>
__device__ __forceinline__ void publish_row(uint32_t* phase) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if(threadIdx.x < COPIES) {
        auto *word = phase + 256 + 64 * threadIdx.x + blockIdx.x;
        uint32_t epoch = __hip_atomic_load(word,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(word,epoch+1u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
    }
}
template<int COPIES, class Guard>
__device__ __forceinline__ void await_row(
    const Guard& g, uint32_t* phase, int row, uint32_t epoch) {
    uint32_t polls=0;
    uint64_t start=0;
    const auto *word = phase+256+64*(blockIdx.x%COPIES)+row;
    while(__hip_atomic_load(word,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT)!=epoch)
        check_wait(g,polls,start);
}

// One 512-thread workgroup per row exchanges O, then publishes both inputs.
// While it waits, 4 K slices x (32 pooler + 16 router) workgroups read
// the original projection weights. 64 + 192 fits one workgroup per CU.
template<int M>
__device__ __forceinline__ void front(const Front &a){
    const int b=blockIdx.x, t=threadIdx.x, w=t/64, r=t%16, q=(t/16)%4;
    if(b<M) {
        // Clear the slot sentinel and compact work list before the top-8 epilogue.
        if(b<32) {
            if(!t)a.counts[b]=0;
            if(!b && t==1)a.counts[32]=0;
            if(!b && t<a.pitch)a.queue[t]=-1;
            if(t<a.stride)a.slots[b*a.stride+t]=M*8;
        }
        fused_o(a.p);
        publish_row<16>(a.seq);
        return;
    }
    int tile=b-M;
    tile=(tile%2*2+tile/8%2)*48+tile/16*4+tile%8/2;
    const int segment=tile/48, tt=tile%48;
    bool router=tt>=32;
    __shared__ uint32_t epoch;
    if(t==0)epoch=++a.seq[b];
    __shared__ __align__(16) u32x4 sm[8192];
    u32x4 weights[32];
    const int col=tt*128+w*16+r;
    if(!router) {
#pragma unroll
        for(int j=0;j<32;j++)
            weights[j]=__builtin_nontemporal_load(a.wpool+col*512+segment*128+q+4*j);
    } else {
#pragma unroll
        for(int j=0;j<16;j++){
            constexpr int CH=M>=64?64:128;
            int v=j*512+t, n=v/CH%32, kk=v%CH+v/(32*CH)*CH;
            weights[j]=__builtin_nontemporal_load(a.wgate+((tt-32)*32+n)*1024+segment*256+kk);
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    __syncthreads();
    if(t<M) await_row<16>(a.p,a.seq,t,epoch);
    __syncthreads();

    constexpr int TILE=M/16;
    if(router){
        constexpr int CH=(M>=64?64:128);
        constexpr int PA=CH*M;
        float_vec4 val={};
        int mr=(w/2)*16+r,n=(w%2)*16+r;
        auto base=make_rsrc(a.p.bnd.output);
#pragma unroll
        for(int group=0;group<256/CH;group++){
            if(group)__syncthreads();
#pragma unroll
            for(int i=0;i<CH*32/512;i++){
                int k=i*512+t,row=k/CH,cc=k%CH;
                sm[PA+row*CH+(cc^(row&15))]=weights[group*(CH*32/512)+i];
            }
#pragma unroll
            for(int i=0;i<M*CH/512;i++){
                int k=i*512+t,row=k/CH,cc=k%CH;
                auto x=__builtin_amdgcn_raw_buffer_load_b128(base,(row*1024+segment*256+group*CH+cc)*16,0,16);
                sm[row*CH+(cc^(row&15))]=x;
            }
            __syncthreads();
            if(w<2*TILE){
#pragma unroll
                for(int k=0;k<CH/4;k++){
                    int c=4*k+q;
                    auto x=sm[mr*CH+(c^r)];
                    auto v=sm[PA+n*CH+(c^r)];
                    val=__builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(b8,x),__builtin_bit_cast(b8,v),val,0,0,0);
                }
            }
        }
        if(w<2*TILE){
#pragma unroll
            for(int i=0;i<4;i++)a.partial[(segment*M+w/2*16+q*4+i)*4608+4096+(tt-32)*32+n]=val[i];
        }

    }else{
        auto base=make_rsrc(a.p.bnd.low);
#pragma unroll
        for(int i=0;i<M/4;i++){
            int m=i*4+t/128,c=t%128;
            sm[m*128+(c^(m&15))]=__builtin_amdgcn_raw_buffer_load_b128(base,(m*512+segment*128+c)*16,0,16);
        }
        __syncthreads();
        float_vec4 out[TILE]={};
#pragma unroll
        for(int k=0;k<16;k++){
            auto wt=glue(weights[2*k],weights[2*k+1]);
#pragma unroll
            for(int i=0;i<TILE;i++) {
                int m=i*16+r,c=k*8+q;
                auto x=glue(sm[m*128+(c^r)],sm[m*128+((c+4)^r)]);
                out[i]=__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(x,wt,out[i],0,0,0,127,0,127);
            }
        }
#pragma unroll
        for(int j=0;j<TILE;j++){
#pragma unroll
            for(int i=0;i<4;i++)a.partial[(segment*M+j*16+q*4+i)*4608+col]=out[j][i];
        }
    }
}


static_assert(sizeof(NormArgs)==72 && sizeof(WaveOArgs)==160 && sizeof(Front)==224);
extern "C" __global__ __launch_bounds__(512,1) void muse_wide_front32(Front a){front<32>(a);}
extern "C" __global__ __launch_bounds__(512,1) void muse_wide_front64(Front a){front<64>(a);}

// Before the routed FFN exchange the opposite bank is free: the current
// layer's QKV has already consumed the previous FFN input. Every row owner
// reads its O slice from all eight peers, in the same order as reduce-scatter.
struct OwnedOutput {
    NormArgs norm;
    ShardPeers group;
    int rows;
    int pad;
};
static_assert(sizeof(OwnedOutput) == 168);

struct TileNorm {
    uint4 w;
    f8x res,al,be;
};
__device__ __forceinline__ TileNorm load_norm8(const NormArgs& a,int i){
    return {a.pre[i], ((const f8x*)a.stream)[1024*blockIdx.x+i],((const f8x*)a.alpha)[i],((const f8x*)a.beta)[i]};
}
// The 512-lane tree above has two eight-element halves per lane.
// Combine adjacent lanes first, then replace the 64th-lane shuffle
// with a sum of adjacent wave totals to preserve its FP32 order.
__device__ __forceinline__ float squares8(const float *x,float *lds, int id) {
    float pp[2];
#pragma unroll
    for(int d=0;d<2;d++) {
        float x0=x[d],x1=x[d+2],x2=x[d+4],x3=x[d+6];
        float z=fmaf(x0,x0,x1*x1)+fmaf(x2,x2,x3*x3);
        pp[d]=z+__shfl_xor(z,1);
    }
    float s=pp[0]+pp[1];
#pragma unroll
    for(int d=16;d>=2;d>>=1)s+=__shfl_xor(s,d);
    s+=__shfl_xor(s,32);
    if((threadIdx.x&63)==0)lds[id/64]=s;
    __syncthreads();
    float e[4];
#pragma unroll
    for(int i=0;i<4;i++) e[i]=(lds[2*i]+lds[2*i+1])+(lds[8+2*i]+lds[9+2*i]);
    return (e[0]+e[2])+(e[1]+e[3]);
}
__device__ __forceinline__ void norm8(const NormArgs& a, const TileNorm& wt,int id, uint4 val){
    __shared__ float sm[48];
    const int off=blockIdx.x*1024+id;
    float x[8],w[8];unpack_bf16x8(val,x);unpack_bf16x8(wt.w,w);
    float ss=squares8(x,sm,id);
    float s=__builtin_amdgcn_rsqf(fmaf(ss,INV_HID,POST_EPS));
#pragma unroll
    for(int i=0;i<8;i++)x[i]=fmaf(wt.res[i],wt.al[i],float(__bf16(x[i]*s))*wt.be[i]);
    __builtin_memcpy(a.new_stream+off*8,x,32);
    ss=squares8(x,sm+16,id);
    s=__builtin_amdgcn_rsqf(fmaf(ss,INV_HID,RMS_EPS));
    float mx=1e-20f;
#pragma unroll
    for(int i=0;i<8;i++){
        x[i]=x[i]*s*w[i];
        mx=fmaxf(mx,fabsf(x[i]));
    }
    __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(u32x4,pack_bf16x8(x)),make_rsrc(a.output),off*16,0,16);
#pragma unroll
    for(int d=1;d<64;d*=2)mx=fmaxf(mx,__shfl_xor(mx,d));
    if((threadIdx.x&63)==0)sm[32+id/64]=mx;
    __syncthreads();
#pragma unroll
    for(int i=0;i<16;i++)mx=fmaxf(mx,sm[32+i]);
    float scale=mx/448.f;
    if(!threadIdx.x)a.scale[blockIdx.x]=scale;
    using xy=uint32_t __attribute__((ext_vector_type(2)));
    xy codes;
#pragma unroll
    for(int j=0;j<2;j++){
        auto q=__builtin_amdgcn_cvt_pk_fp8_f32(x[4*j]/scale,x[4*j+1]/scale,0u,false);
        codes[j]=__builtin_amdgcn_cvt_pk_fp8_f32(x[4*j+2]/scale,x[4*j+3]/scale,q,true);
    }
    __builtin_amdgcn_raw_buffer_store_b64(codes,make_rsrc(a.low),off*8,0,16);
}
// The row owner issues the local normalization loads before the peer
// handshake. Read all eight BF16 contributions before adding in rank order.
__device__ __forceinline__ void owned_output(const OwnedOutput& a) {
    const auto& g = a.group;
    const int row = blockIdx.x, tid = threadIdx.x;
    const int stride = a.rows == 16 ? 64 : 72;
    const int index = tid ^ (((row + g.rank * 3) * stride) & 1023);
    const int start = FFN_START + g.bank * FFN_PLANE;
    const uint4* src[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        src[i] = (const uint4*)(g.peers.p[i] + start) + (g.rank * a.rows + row) * 1024;
    TileNorm weights = load_norm8(a.norm, index);
    __builtin_amdgcn_sched_barrier(0);
    if (tid < 8) {
        int slot = FFN_SLOT + row;
        uint32_t ep = __shfl(tid == 0 ? g.phase[slot] + 1u : 0u, 0);
        if (tid == 0) g.phase[slot] = ep;
        if (tid != g.rank) shard_wait(g, tid, slot, ep);
    }
    __syncthreads();
    uint4 pairs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) pairs[i] = shard_load(src[i] + index);
    __builtin_amdgcn_sched_barrier(0);
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float tmp[8];
        unpack_bf16x8(pairs[i], tmp);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[j] = i == 0 ? tmp[j] : acc[j] + tmp[j];
    }
    norm8(a.norm, weights, index, pack_bf16x8(acc));
}

extern "C" __global__ __launch_bounds__(1024, 1) void muse_wide_owned_output(OwnedOutput a) {
    owned_output(a);
}

// Consumer workgroups hold a tile of the replicated pooler or router
// while the row owners fetch all eight contributions to O. The two
// projections keep their four 2048-channel K slices in FP32.
struct OwnedFront {
    OwnedOutput owner;
    const u32x4 *pool, *router;
    float* partial;
    uint32_t* phase;
};
static_assert(sizeof(OwnedFront) == 200);

template<int H>
__device__ __forceinline__ void owned_front(const OwnedFront& a) {
    static_assert(H == 8 || H == 16 || H == 32 || H == 64);
    // Each pair of waves streams 16 pooler output columns. The first
    // wave keeps K0 packets per lane. The second gives it the remaining
    // packets via LDS. For H=64, process two 32-row chunks to keep LDS at 128 KiB.
    constexpr int PW = H == 16 ? 7 : 8;
    constexpr int CHUNK = H == 64 ? 16 : H;
    constexpr int K0 = H == 64 ? 18 : (CHUNK == 32 ? 24 : 16);
    constexpr int K1 = 32 - K0;
    constexpr int POOL = (256 + PW - 1) / PW;
    constexpr int PER_SPLIT = POOL + 16;
    constexpr int ROW_TILES = (CHUNK + 15) / 16;
    static_assert(H + 4 * PER_SPLIT <= 256);
    const int b = blockIdx.x, t = threadIdx.x;
    if (b < H) {
        owned_output(a.owner);
        publish_row<16>(a.phase);
        return;
    }

    const int id = b - H;
    const int seg = H == 8 ? id / PER_SPLIT : id % 4;
    const int tile = H == 8 ? id % PER_SPLIT : id / 4;
    const int wave = t / 64, lane = t % 64, r = lane % 16, q = lane / 16;
    const int col = (tile * PW + wave % PW) * 16 + r;
    constexpr int X = CHUNK * 128;
    static_assert(PW * 64 * K1 >= 4096);
    __shared__ __align__(16) u32x4 sm[X + PW * 64 * K1];
    __shared__ uint32_t epoch;
    if (t == 0) epoch = ++a.phase[b];
    u32x4 weights[K0];
    if (tile < POOL) {
        if (wave < 2 * PW && col < 4096) {
            const int half = wave / PW;
            const auto* src = a.pool + col * 512 + seg * 128 + half * K0 * 4 + q;
#pragma unroll
            for (int j = 0; j < K0; ++j)
                if (half == 0 || j < K1) weights[j] = __builtin_nontemporal_load(src + 4 * j);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = j * 1024 + t, n = (i / 128) % 32, k = i % 128 + i / 4096 * 128;
            const auto* src = a.router + ((tile - POOL) * 32 + n) * 1024;
            weights[j] = __builtin_nontemporal_load(src + seg * 256 + k);
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    __syncthreads();
    if (t < H) await_row<16>(a.owner.group, a.phase, t, epoch);
    __syncthreads();

    if (tile < POOL) {
        if (wave >= PW && wave < 2 * PW && col < 4096) {
#pragma unroll
            for (int j = 0; j < K1; ++j)
                sm[X + ((wave - PW) * K1 + j) * 64 + lane] = weights[j];
        }
        const auto base_ptr = make_rsrc(a.owner.norm.low);
        for (int m0 = 0; m0 < H; m0 += CHUNK) {
            if (m0) __syncthreads();
#pragma unroll
            for (int j = 0; j < CHUNK / 8; ++j) {
                const int row = 8 * j + t / 128, c = t % 128;
                sm[row * 128 + (c ^ (row & 15))] = __builtin_amdgcn_raw_buffer_load_b128(
                    base_ptr, ((m0 + row) * 512 + seg * 128 + c) * 16, 0, 16);
            }
            __syncthreads();
            if (wave < PW && col < 4096) {
                float_vec4 acc[ROW_TILES] = {};
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const int index = X + (wave * K1 + 2 * k - K0) * 64 + lane;
                    const auto wt = k < K0 / 2 ? glue(weights[2 * k], weights[2 * k + 1])
                                               : glue(sm[index], sm[index + 64]);
#pragma unroll
                    for (int j = 0; j < ROW_TILES; ++j) {
                        const int row = (j * 16 + r) % CHUNK, c = k * 8 + q;
                        const auto x = glue(sm[row * 128 + (c ^ (row & 15))],
                                            sm[row * 128 + ((c + 4) ^ (row & 15))]);
                        acc[j] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
                            x, wt, acc[j], 0, 0, 0, 127, 0, 127);
                    }
                }
                if (q * 4 < CHUNK) {
#pragma unroll
                    for (int j = 0; j < ROW_TILES; ++j) {
#pragma unroll
                        for (int d = 0; d < 4; ++d)
                            a.partial[(seg * H + m0 + j * 16 + q * 4 + d) * 4608 + col] = acc[j][d];
                    }
                }
            }
        }
        return;
    }

    // Both BF16 operands use the same 16-row swizzle. Form one
    // 32-column tile per router group, in increasing K order.
    const auto base_ptr = make_rsrc(a.owner.norm.output);
    const int n = 4096 + (tile - POOL) * 32 + wave % 2 * 16 + r;
    for (int m0 = 0; m0 < H; m0 += CHUNK) {
        if (m0) __syncthreads();
        float_vec4 acc = {};
#pragma unroll
        for (int block = 0; block < 2; ++block) {
            if (block) __syncthreads();
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int row = j * 8 + t / 128, c = t % 128;
                sm[X + row * 128 + (c ^ (row & 15))] = weights[block * 4 + j];
            }
#pragma unroll
            for (int j = 0; j < CHUNK / 8; ++j) {
                const int row = j * 8 + t / 128, c = t % 128;
                const int offset = (m0 + row) * 1024 + seg * 256 + block * 128 + c;
                sm[row * 128 + (c ^ (row & 15))] =
                    __builtin_amdgcn_raw_buffer_load_b128(base_ptr, offset * 16, 0, 16);
            }
            __syncthreads();
            if (wave < ROW_TILES * 2) {
#pragma unroll
                for (int k = 0; k < 32; ++k) {
                    const int nr = wave % 2 * 16 + r, m = (wave / 2 * 16 + r) % CHUNK;
                    const int c = k * 4 + q;
                    const auto x = sm[m * 128 + (c ^ (m & 15))];
                    const auto v = sm[X + nr * 128 + (c ^ r)];
                    acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(
                        __builtin_bit_cast(b8, x), __builtin_bit_cast(b8, v), acc, 0, 0, 0);
                }
            }
        }
        if (wave < ROW_TILES * 2 && q * 4 < CHUNK) {
#pragma unroll
            for (int d = 0; d < 4; ++d)
                a.partial[(seg * H + m0 + wave / 2 * 16 + q * 4 + d) * 4608 + n] = acc[d];
        }
    }
}

extern "C" __global__ __launch_bounds__(1024, 1) void muse_wide_owned8(OwnedFront a) {
    owned_front<8>(a);
}
extern "C" __global__ __launch_bounds__(1024, 1) void muse_wide_owned16(OwnedFront a) {
    owned_front<16>(a);
}
extern "C" __global__ __launch_bounds__(1024, 1) void muse_wide_owned32(OwnedFront a) {
    owned_front<32>(a);
}

struct LocalGuard {
    Peers8 peers;
    uint32_t rank, pad;
    uint64_t deadline_ticks;
};
template<class Guard, int H_SEND = 8>
struct QNext {
    BoundaryArgs bnd;
    const u32x4* w;
    float* p;
    uint32_t* seq;
    Guard group;

    __device__ float row_scale(int r) const { return bnd.xs[r]; }
    __device__ void await_unpool(int, uint32_t) const {}
    __device__ void send(int col, uint4 v) const { write_hidden<H_SEND == 64 ? 3 : 1>(group, H_SEND, col, v); }
    __device__ void sync() const { sync_hidden(group); }
    __device__ void await_input(int r, uint32_t epoch) const {
        await_row<32>(group, seq, r, epoch);
    }
};
static_assert(sizeof(QNext<LocalGuard>) == 192 && sizeof(QNext<ShardPeers>) == 200);
template<int M, int H = M, bool SCALED = true, bool BF16_IN = false, class Guard>
__device__ __forceinline__ void post_project(const QNext<Guard, H>& a) {
    const int b = blockIdx.x;
    if (b < H) {
        normalize_for_qkv<H, QNext<Guard, H>, SCALED, (H != M), BF16_IN>(a, b, 0);
        publish_row<32>(a.seq);
        return;
    }
    __shared__ uint32_t epoch;
    if (threadIdx.x == 0) epoch = ++a.seq[b];
    const int id = b - H;
    project_qkv_tile<M, H>(a, id % 8 * 24 + id / 8, epoch);
}

extern "C" __global__ __launch_bounds__(512,1) void muse_wide_post32(QNext<LocalGuard, 32> a) { post_project<32, 32, true, false>(a); }
extern "C" __global__ __launch_bounds__(512,1) void muse_wide_post64(QNext<LocalGuard, 64> a) { post_project<64, 64, true, false>(a); }
extern "C" __global__ __launch_bounds__(512,1) void muse_wide_post_shard64(QNext<ShardPeers, 8> a) {
    post_project<64, 8, true, false>(a);
}
extern "C" __global__ __launch_bounds__(512,1) void muse_wide_post32_bf16(QNext<LocalGuard, 32> a) { post_project<32, 32, false, false>(a); }
extern "C" __global__ __launch_bounds__(512,1) void muse_wide_post64_bf16(QNext<LocalGuard, 64> a) { post_project<64, 64, false, false>(a); }
extern "C" __global__ __launch_bounds__(512,1) void muse_wide_post_shard64_bf16(QNext<ShardPeers, 8> a) {
    post_project<64, 8, false, false>(a);
}
extern "C" __global__ __launch_bounds__(512,1) void muse_wide_post32_bf16in(QNext<LocalGuard, 32> a) { post_project<32, 32, false, true>(a); }
extern "C" __global__ __launch_bounds__(512,1) void muse_wide_post_shard64_bf16in(QNext<ShardPeers, 8> a) {
    post_project<64, 8, false, true>(a);
}
