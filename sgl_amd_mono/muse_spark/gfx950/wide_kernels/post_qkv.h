// SPDX-License-Identifier: Apache-2.0
// Shared by the split and the fused FFN-to-QKV paths. Both preserve
// the two BF16 rounding points, the RMS trees and the eight FP32 K slices.
#pragma once

using b8 = __bf16 __attribute__((ext_vector_type(8)));
using f8x = float __attribute__((ext_vector_type(8)));
using a4 = float __attribute__((ext_vector_type(4)));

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
__device__ __forceinline__ void round_bf16x8_inplace(float v[8]) {
    uint4 pk = pack_bf16x8(v);
    unpack_bf16x8(pk, v);
}
__device__ __forceinline__ float dpp_warp_sum64(float v) {
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x111, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x112, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x114, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x118, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x142, 0xa, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x143, 0xc, 0xf, true));
    return v;
}

struct BoundaryArgs {
    const float* p_unp;         // [2, M, 8192] fp32
    const float* xs;            // [M] fp32 (fbuf_scale)
    const float* ws;            // [8192] fp32 (unpool_ws)
    float* stream;              // [M, 8192] fp32
    const uint4* post_w;        // [8192] bf16
    const float* alpha;         // [8192] fp32
    const float* beta;          // [8192] fp32
    const uint4* next_w;        // [8192] bf16
    uint4* out_next;             // [M, 8192] bf16
    uint4* aux_out;             // [M, 8192] bf16 or nullptr
    int32_t aux_stride_u4;
    int32_t M;
};

static_assert(sizeof(BoundaryArgs) == 88, "unexpected boundary layout");

// Finish the split unpool and issue the next BF16 projection. Two 8-value
// packs per thread preserve the 16-wave boundary's two reduction trees.
__device__ __forceinline__ float total16(const float* a) {
    float4 q0=((const float4*)a)[0],q1=((const float4*)a)[1],q2=((const float4*)a)[2],q3=((const float4*)a)[3];
    return ((q0.x+q0.y)+(q0.z+q0.w)) + ((q1.x+q1.y)+(q1.z+q1.w)) + ((q2.x+q2.y)+(q2.z+q2.w)) + ((q3.x+q3.y)+(q3.z+q3.w));
}
template<int M, class Task, bool SCALED = true, bool SHARDED = (M == 8), bool BF16_IN = false>
__device__ __forceinline__ void normalize_for_qkv(const Task& a, int r, uint32_t epoch) {
    const auto& x = a.bnd;
    int t=threadIdx.x;
    __shared__ __align__(16) float sums[32];
    float scale = 1.f;
    if constexpr (SCALED && !BF16_IN) scale = a.row_scale(r);
    uint4 pw[2],nw[2];
    f8x st[2],al[2],be[2],ws[2];
#pragma unroll
    for (int j=0;j<2;j++){
        int p=t+j*512;
        pw[j]=x.post_w[p]; nw[j]=x.next_w[p];
        st[j]=((const f8x*)x.stream)[r*1024+p];
        al[j]=((const f8x*)x.alpha)[p]; be[j]=((const f8x*)x.beta)[p];
        if constexpr (SCALED && !BF16_IN) ws[j]=((const f8x*)x.ws)[p];
    }
    a.await_unpool(r, epoch);
    float u[2][8],ns[2][8];
    rsrc_t buf=make_rsrc(x.p_unp);
#pragma unroll
    for(int j=0;j<2;j++){
        int p=r*1024+t+512*j;
        float w[8];
        unpack_bf16x8(pw[j],w);
        if constexpr (BF16_IN) {
            u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(buf, 16*p, 0, CPOL_SYS_VOL);
            unpack_bf16x8(make_uint4(v[0], v[1], v[2], v[3]), u[j]);
        } else {
#pragma unroll
            for(int k=0;k<2;k++){
                auto p0=__builtin_amdgcn_raw_buffer_load_b128(buf,32*p+16*k,0,16);
                auto p1=__builtin_amdgcn_raw_buffer_load_b128(buf,32*p+16*k+32768*M,0,16);
#pragma unroll
                for(int i=0;i<4;i++) {
                    float s = __uint_as_float(p0[i])+__uint_as_float(p1[i]);
                    if constexpr (SCALED) s = s*scale*ws[j][4*k+i];
                    u[j][4*k+i]=s;
                }
            }
            round_bf16x8_inplace(u[j]);
        }
#pragma unroll
        for(int k=0;k<8;k++)u[j][k]*=w[k];
        round_bf16x8_inplace(u[j]);
        float ss=0.f;
#pragma unroll
        for(int k=0;k<8;k++)ss+=u[j][k]*u[j][k];
        ss=dpp_warp_sum64(ss);
        if((t&63)==63)sums[j*8+t/64]=ss;
    }
    __syncthreads();

    float r1=1.f/__builtin_amdgcn_sqrtf(total16(sums)*(1.f/8192)+1e-8f);
#pragma unroll
    for(int j=0;j<2;j++){
#pragma unroll
        for(int k=0;k<8;k++)u[j][k]*=r1;
        round_bf16x8_inplace(u[j]);
        float ss=0.f;
#pragma unroll
        for(int k=0;k<8;k++){
            float v=al[j][k]*st[j][k]+be[j][k]*u[j][k];
            ns[j][k]=v;
            ss+=v*v;
        }
        if(x.aux_out)x.aux_out[r*x.aux_stride_u4+t+j*512]=pack_bf16x8(ns[j]);
        __builtin_memcpy(x.stream+(r*1024+t+j*512)*8,ns[j],32);
        ss=dpp_warp_sum64(ss);
        if((t&63)==63)sums[16+j*8+t/64]=ss;
    }
    __syncthreads();
    float r2=1.f/__builtin_amdgcn_sqrtf(total16(sums+16)*(1.f/8192)+1e-5f);
#pragma unroll
    for(int j=0;j<2;j++){
        float w[8]; unpack_bf16x8(nw[j],w);
#pragma unroll
        for(int k=0;k<8;k++)ns[j][k]=ns[j][k]*r2*w[k];
        uint4 packet = pack_bf16x8(ns[j]);
        if constexpr (SHARDED)
            a.send(t + 512 * j, packet);
        else
            __builtin_amdgcn_raw_buffer_store_b128(
                __builtin_bit_cast(u32x4, packet), make_rsrc(x.out_next),
                (r * 1024 + t + j * 512) * 16, 0, 16);
    }
    if constexpr (SHARDED) a.sync();
}

// Six waves read one 96-column tile; wave 7 waits for the normalized rows.
template<int M, int H, class Task>
__device__ __forceinline__ void project_qkv_tile_sm(const Task& a, int id, const uint32_t& epoch, u32x4* x) {
    constexpr int WW = 6;
    constexpr int CHUNK = M == 32 ? 32 : 64;
    static_assert(M == 32 || (M >= 64 && M % 64 == 0));
    const int t = threadIdx.x;
    int wave=t/64, r=t%16,q=t%64/16;
    int k0 = id / 24;
    int group = id % 24;
    int col=(group*WW+wave)*16+r;
    u32x4 hold[32];
    if(wave<WW){
#pragma unroll
        for(int j=0;j<32;j++)hold[j]=__builtin_nontemporal_load(a.w+col*1024+k0*128+q+j*4);
    }
    __builtin_amdgcn_sched_barrier(0);
    __syncthreads();
    // The last wave owns no weights; its waits do not queue behind them.
    // Each sharded producer covers the corresponding row on all eight ranks.
    if (t >= 448 && t < 448 + H) a.await_input(t - 448, epoch);
    __syncthreads();
    const rsrc_t xbuf = make_rsrc(a.bnd.out_next);
    for (int base = 0; base < M; base += CHUNK) {
        if (base) __syncthreads();
        // Direct loads place each wave in 64 consecutive LDS slots. Apply
        // the inverse swizzle to the source lane to keep the MFMA layout.
        // SC1 matches the device-scope stores in normalize_for_qkv.
#pragma unroll
        for(int j=0;j<CHUNK/4;j++){
            int row=j*4+t/128, off=t%128;
            if constexpr (M == 32) {
                const auto* src = a.bnd.out_next + row*1024 + k0*128 + (off^(row&15));
                __builtin_amdgcn_global_load_lds(
                    (__attribute__((address_space(1))) void*)src,
                    (__attribute__((address_space(3))) void*)(x+j*512+wave*64), 16, 0, 16);
            } else {
                x[row*128+(off^(row&15))]=__builtin_amdgcn_raw_buffer_load_b128(
                    xbuf,16*((base+row)*1024+k0*128+off),0,16);
            }
        }
        if constexpr (M == 32) __builtin_amdgcn_s_waitcnt(0);
        __syncthreads();
        if(wave<WW) {
            a4 acc[CHUNK/16]={};
#pragma unroll
            for(int k=0;k<32;k++){
                b8 w=__builtin_bit_cast(b8,hold[k]);
#pragma unroll
                for(int j=0;j<CHUNK/16;j++){
                    const auto act=__builtin_bit_cast(b8,x[(16*j+r)*128+((4*k+q)^r)]);
                    acc[j]=__builtin_amdgcn_mfma_f32_16x16x32_bf16(act,w,acc[j],0,0,0);
                }
            }
#pragma unroll
            for(int j=0;j<CHUNK/16;j++){
#pragma unroll
                for(int z=0;z<4;z++)
                    a.p[(k0*M+base+16*j+4*q+z)*2304+col]=acc[j][z];
            }
        }
    }
}

template<int M, int H, class Task>
__device__ __forceinline__ void project_qkv_tile(const Task& a, int id, const uint32_t& epoch) {
    constexpr int CHUNK = M == 32 ? 32 : 64;
    __shared__ __align__(16) u32x4 x[CHUNK*128];
    project_qkv_tile_sm<M, H>(a, id, epoch, x);
}
