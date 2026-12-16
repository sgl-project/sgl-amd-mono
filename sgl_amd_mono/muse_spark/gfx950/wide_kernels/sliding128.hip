// SPDX-License-Identifier: Apache-2.0
// TP8 DFlash verify, 16 requests x 8 BF16 query rows on 16-token pages.
// The 16 waves of a workgroup first form the 16 splits of one query pair
// and KV head. After the barrier a wave merges one query head, in the
// same order as SGLang's verify_reduce_norm_gate.
#include <hip/hip_runtime.h>
#include <cstdint>
using bf8 = __bf16 __attribute__((ext_vector_type(8)));
using bf2 = __bf16 __attribute__((ext_vector_type(2)));
using intpair = int __attribute__((ext_vector_type(2)));
using fp4 = float __attribute__((ext_vector_type(4)));
__device__ __forceinline__ float exp2hw(float a){
    return __builtin_amdgcn_exp2f(a);
}

struct Sliding {
    const float *planes;
    const int64_t *pos;
    const float *cos_sin;
    const void *locations;
    const int64_t *remap;
    uint8_t *kc, *vc;
    const int *lens, *table;
    const float *ks, *vs;
    __bf16 *out;
    int stride, wide_loc;
    float eps, qscale;
};
static_assert(sizeof(Sliding)==112);

template<int REQS>
__device__ __forceinline__ float partial(const Sliding& a,int row,int head,int d) {
    const float *p=a.planes+row*2304+head*64+d;
    float x=p[0];
#pragma unroll
    for(int i=1;i<8;i++)x+=p[i*(8*REQS)*2304];
    return float(__bf16(x));
}
template<bool Q>
__device__ __forceinline__ float norm(const Sliding& a,float v,int row,int d,float eps){
    float co=1.f,sn=0.f;
    if(a.cos_sin){
        auto pos=a.pos[row]*64;
        co=float(__bf16(a.cos_sin[pos+d/2]));
        sn=float(__bf16(a.cos_sin[pos+32+d/2]));
    }
    float ss=v*v;
#pragma unroll
    for(int k=8;k;k>>=1)ss+=__shfl_xor(ss,k);
    ss+=__shfl_xor(ss,16);
    ss+=__shfl_xor(ss,32);
    v=float(__bf16(v*__builtin_amdgcn_rsqf(fmaf(ss,1.f/64,eps))));
    if constexpr(Q)v=float(__bf16(v*a.qscale));
    if(a.cos_sin) {
        float other=__shfl_xor(v,1);
        float a0=float(__bf16(co*v));
        float a1=float(__bf16(sn*((d&1)?other:-other)));
        v=float(__bf16(a0+a1));
    }
    return v;
}

// Each CTA consumes its own copy of this step's eight KV pairs. Only
// the last query pair writes the cache. No other CTA may fetch a new
// slot from global memory while that write is in flight.
template<int REQS>
__device__ __forceinline__ void fetch(const Sliding& a,int seq,int kv,int qt,float eps,
                                     float ks,float vs,__bf16 *qs,uint8_t* step,float &ga){
    const int w=threadIdx.x/64,l=threadIdx.x%64;
    int row=seq*8+2*qt+(w>>3);
    int head=kv*8+(w&7);
    int kvrow=seq*8+(w&7);
    float x=partial<REQS>(a,row,head,l);
    ga=partial<REQS>(a,row,20+head,l);
    float z=partial<REQS>(a,kvrow,16+kv+2*(w>>3),l);
    float q=norm<true>(a,x,row,l,eps);
    if(w<8)z=norm<false>(a,z,kvrow,l,eps);
    qs[w*64+l]=__bf16(q);
    using i16x2=short __attribute__((ext_vector_type(2)));
    uint8_t u=__builtin_amdgcn_cvt_scalef32_pk_fp8_f32(i16x2{0,0},z/(w<8?ks:vs),0.f,1.f,false)[0];
    step[w*64+l]=u;
    if(qt==3){
        int64_t slot=a.wide_loc ? ((const int64_t*)a.locations)[kvrow] : ((const int*)a.locations)[kvrow];
        if(slot>=0){
            if(a.remap)slot=a.remap[slot];
            if(slot>=0)(w<8?a.kc:a.vc)[slot*128+kv*64+l]=u;
        }
    }
}

__device__ __forceinline__ bf8 decode8(unsigned x,unsigned y){
    bf2 lo=__builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(x,1.0f,false);
    bf2 hi=__builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(x,1.0f,true);
    bf2 a=__builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(y,1.0f,false);
    bf2 b=__builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(y,1.0f,true);
    return bf8{lo[0],lo[1],hi[0],hi[1],a[0],a[1],b[0],b[1]};
}
__device__ __forceinline__ int rid(int batch,int kv,int tile,int row){
    return ((batch*8+tile*2+(row>>3))*16+kv*8+(row&7));
}
__device__ __forceinline__ float pair64(const fp4 x[4]){
    float y[2];
#pragma unroll
    for(int j=0;j<2;j++){
        float d0=x[0][j]+x[0][j+2],d1=x[1][j]+x[1][j+2];
        float d2=x[2][j]+x[2][j+2],d3=x[3][j]+x[3][j+2];
        float a=d0+d1,b=d2+d3;
        y[j]=(a+__shfl_xor(a,32))+(b+__shfl_xor(b,32));
    }
    float t=y[0]+y[1];
    return t+__shfl_xor(t,16);
}
struct alignas(16) Frag {
    union {
        uint8_t v[4096];
        fp4 scores[16][16];
    };
};
struct CacheLine {
    uint2 k[4][2];
    uint4 v[4];
};
// Swizzle groups of four K rows so two 16x16x32 instructions consume
// the BF16 probabilities in the reference 32x32x16 instruction order.
// Tail pages may be absent. Never fetch a page outside the live window.
__device__ __forceinline__ CacheLine gather64(const Sliding& a,int seq,int kv,int lo,int hi,int start,int ctx,const uint8_t *step){
    const int l=threadIdx.x%64,g=l/16,r=l%16;
    const int u=l>>2, pack=(l&3)^(u>>2);
    CacheLine data;
    int pages[4];
#pragma unroll
    for(int j=0;j<4;j++){
        int idx=start+16*j;
        pages[j]=(idx<hi&&idx+16>lo)?a.table[seq*a.stride+idx/16]:0;
    }
    const uint8_t *k0=a.kc+kv*64;
    const uint8_t *v0=a.vc+kv*64;

#pragma unroll
    for(int j=0;j<4;j++){
        int kp=(j&2)*16+(r/8)*16+(j%2)*8+(r%8);
        int pg=r<8?pages[j&2]:pages[(j&2)+1];
        int vz=start+j*16+u-ctx,z=start+kp-ctx;
        int64_t off=int64_t(pg)*2048+(kp%16)*128+g*8;
        int64_t va=int64_t(pages[j])*2048+u*128+16*pack;
            if(z>=0&&z<8){
                data.k[j][0]=*(const uint2*)(step+z*64+g*8);
                data.k[j][1]=*(const uint2*)(step+z*64+g*8+32);
            }else if(z<0&&start+kp>=lo){
                data.k[j][0]=*(const uint2*)(k0+off);
                data.k[j][1]=*(const uint2*)(k0+off+32);
            }else data.k[j][0]=data.k[j][1]=make_uint2(0,0);
            if(vz>=0&&vz<8)data.v[j]=*(const uint4*)(step+512+vz*64+16*pack);
            else if(vz<0&&start+j*16+u>=lo)data.v[j]=*(const uint4*)(v0+va);
            else data.v[j]=make_uint4(0,0,0,0);
    }
    return data;
}
__device__ __forceinline__ void compute64(const CacheLine& cl,Frag& mem,int base,int query,float scale,const bf8 q[2],float &mx,float &den,fp4 a[4]){
    const int l=threadIdx.x%64,g=l>>4,r=l&15;
    // Interleave four-value groups across the pair of pages for the PV MFMA.
#pragma unroll
    for(int j=0;j<4;j++){
        int u=l>>2,sub=j&1;
        int row=16*sub+(u%4)+(u/4%2)*8+u/8*4;
        *(uint4*)(mem.v+(j/2)*2048+row*64+(((l&3)^(u>>2)^(row>>2))&3)*16)=cl.v[j];
    }
    fp4 scores[4];
    float hi=mx;
#pragma unroll
    for(int j=0;j<4;j++){
        fp4 s={};
#pragma unroll
        for(int h=0;h<2;h++){
            uint2 w=cl.k[j][h];
            s=__builtin_amdgcn_mfma_f32_16x16x32_bf16(decode8(w.x,w.y),q[h],s,0,0,0);
        }
#pragma unroll
        for(int d=0;d<4;d++){
            int gap=query-(base+32*(j/2)+16*(g/2)+8*(j%2)+4*(g%2)+d);
            scores[j][d]=(gap>=0 && gap<2047)?s[d]*scale:-__builtin_inff();
            hi=fmaxf(hi,scores[j][d]);
        }
    }
    hi=fmaxf(hi,__shfl_xor(hi,32));
    hi=fmaxf(hi,__shfl_xor(hi,16));
    if(hi==-__builtin_inff())hi=0;
    const float corr=__builtin_amdgcn_exp2f(mx-hi);
    mx=hi;
#pragma unroll
    for(int i=0;i<4;i++){
#pragma unroll
        for(int j=0;j<4;j++)scores[i][j]=__builtin_amdgcn_exp2f(scores[i][j]-hi);
        a[i]*=corr;
    }
    den=fmaf(den,corr,pair64(scores));

    __builtin_amdgcn_s_waitcnt(0xc07f);
#pragma unroll
    for(int h=0;h<2;h++){
        bf8 p;
#pragma unroll
        for(int d=0;d<8;d++)p[d]=__bf16(scores[2*h+d/4][d&3]);
        int key_row=8*g+r/2, sw=(key_row/4)&3;
        int offset=h*2048+key_row*64+(r%2)*8;
#pragma unroll
        for(int d=0;d<4;d++){
            intpair raw=__builtin_amdgcn_ds_read_tr8_b64_v2i32(
                reinterpret_cast<intpair*>(mem.v+offset+(sw^d)*16));
            a[d]=__builtin_amdgcn_mfma_f32_16x16x32_bf16(decode8(raw[0],raw[1]),p,a[d],0,0,0);
        }
    }
}
template<int REQS>
__device__ __forceinline__ void muse_window_impl(Sliding a) {
    // Match the reference cache conversion for finite values outside
    // E4M3 range. FP16_OVFL is per wave and is also used by FP8 casts.
    asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1" ::: "memory");
    const int t=threadIdx.x,l=t%64,w=t/64,g=l/16,r=l%16;
    const int seq=blockIdx.x%REQS, kv=blockIdx.x/(4*REQS), qt=(blockIdx.x/REQS)%4;
    const int context=a.lens[seq]-8;
    const int qpos=context+2*qt+(r>>3);
    const int lo=max(0,context-2046), hi=max(0,context+8);
    const int start=lo/64,stop=(hi+63)/64;
    const int span=(stop-start+15)/16;
    const int block0=start+span*w;
    int steps=max(0,min(span,stop-block0));
    __shared__ __align__(16) uint8_t fresh[1024];
    __shared__ __align__(16) __bf16 queries[16*64];
    float saved;
    fetch<REQS>(a,seq,kv,qt,a.eps,*a.ks,*a.vs,queries,fresh,saved);
    __syncthreads();
    const auto *qline=(bf8*)queries+r*8;
    bf8 q[2]={qline[g],qline[g+4]};
    float scale=__uint_as_float(0x3e38aa3b)*(*a.ks);  // log2(e) / sqrt(64) times K scale
    fp4 acc[4]={};
    float mx=-__builtin_inff(),den=0;
    __shared__ Frag mem[16];
    __shared__ float maxs[16][16],dens[16][16];
    for (int k=0;k<steps;k++) {
        int pos=(block0+k)*64;
        CacheLine chunk=gather64(a,seq,kv,lo,hi,pos,context,fresh);
        compute64(chunk,mem[w],pos,qpos,scale,q,mx,den,acc);
    }
    {
        if(g==0) {
            maxs[w][r]=mx;
            dens[w][r]=den;
        }
#pragma unroll
        for(int i=0;i<4;i++)mem[w].scores[r][(i*4+g)^r]=acc[i];
        __syncthreads();
    const int d=l%16,row=rid(seq,kv,qt,w);
    float gate=saved;
    float d0=dens[d][w];
    float m0=maxs[d][w];
    float v[16],wt[16];
#pragma unroll
    for(int i=0;i<16;i++)v[i]=mem[i].scores[w][(l/4)^w][l&3];
    float hi=d0>0?m0:-1e30f;
#pragma unroll
    for(int delta=8;delta;delta>>=1)hi=fmaxf(hi,__shfl_xor(hi,delta,16));
    float w0=d0>0?exp2hw(m0-hi):0.f;
    float tot=fmaf(d0,w0,__shfl_xor(d0*w0,8,16));
#pragma unroll
    for(int i=4;i;i>>=1)tot+=__shfl_xor(tot,i,16);
    tot=__shfl(tot,l>=32?8:0,16);
#pragma unroll
    for(int i=0;i<16;i++)wt[i]=__shfl(w0,i,16);
    // The denominator above uses opposite FMA orders in its two halves.
    // For the numerator, pair split j with j+4 before summing the groups.
    float z[4];
#pragma unroll
    for(int j=0;j<4;j++){
        z[j]=fmaf(v[j],wt[j],v[j+4]*wt[j+4])+fmaf(v[j+8],wt[j+8],v[j+12]*wt[j+12]);
    }
    float p=(z[0]+z[2])+(z[1]+z[3]);
    float inv=tot>0.f?(1.f/tot)*(*a.vs):0.f;
    float x=float(__bf16(p*inv));

    float pair=__shfl_xor(x,2);
    float q=(l&2)==0?x:pair;
    float r=(l&2)==0?pair:x;
    float ss=fmaf(q,q,r*r);
    ss+=__shfl_xor(ss,1);
#pragma unroll
    for(int k=32;k>=4;k>>=1)ss+=__shfl_xor(ss,k);
    float factor=1.f/__builtin_amdgcn_sqrtf(fmaf(ss,1.f/64,a.eps));
    float sigmoid=1.f/(1.f+exp2hw(gate*-1.4426950408889634f));
    a.out[row*64+l]=__bf16(x*factor*sigmoid);

    }
}

extern "C" __global__ __launch_bounds__(1024, 1)
void muse_window128(Sliding a) { muse_window_impl<16>(a); }
extern "C" __global__ __launch_bounds__(1024, 1)
void muse_window256(Sliding a) { muse_window_impl<32>(a); }
