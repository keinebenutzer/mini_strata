// Shape-independent CUDA kernels for the native MiniCPM5 bring-up. No full-size
// dequantized matrix. These are deliberately straightforward parity kernels.
#include "mcp5_cuda_api.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdexcept>

namespace strata::minicpm5::cuda_detail {
namespace {
using U8 = unsigned char;
constexpr int T = 128;
__device__ float half_at(const U8* p) {
    unsigned short bits = unsigned(p[0]) | (unsigned(p[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}
__device__ float weight(uint32_t type, const U8* row, int i) {
    if (type == 0) return reinterpret_cast<const float*>(row)[i];
    if (type == 1) return half_at(row + 2*size_t(i));
    if (type == 30) return __uint_as_float((unsigned(row[2*size_t(i)]) | unsigned(row[2*size_t(i)+1]) << 8) << 16);
    if (type == 2) {
        const U8* b = row + size_t(i/32)*18; int j = i%32;
        int q = j < 16 ? b[2+j]&15 : b[2+j-16]>>4;
        return half_at(b)*float(q-8);
    }
    if (type == 8) {
        const U8* b = row + size_t(i/32)*34;
        return half_at(b)*float(static_cast<signed char>(b[2+i%32]));
    }
    const int j = i % 256;
    if (type == 14) {
        const U8* b = row + size_t(i/256)*210;
        int half = j/128, lane = j%32, group = (j%128)/32;
        int lo = b[64*half + (group%2)*32 + lane];
        lo = group < 2 ? lo&15 : lo>>4;
        int hi = (b[128+32*half+lane] >> (2*group)) & 3;
        int sc = static_cast<signed char>(b[192+8*half+2*group+lane/16]);
        return half_at(b+208)*float(sc)*float((lo | (hi<<4))-32);
    }
    // Q4_K / Q5_K: independent scale and minimum per 32 weights.
    const bool q5 = type == 13;
    const U8* b = row + size_t(i/256)*(q5 ? 176 : 144);
    const U8* s = b+4; int group = j/32, lane = j%32;
    int scale = group < 4 ? s[group]&63 : (s[group+4]&15) | ((s[group-4]>>6)<<4);
    int minv = group < 4 ? s[group+4]&63 : (s[group+4]>>4) | ((s[group]>>6)<<4);
    int q = b[(q5 ? 48 : 16)+(group/2)*32+lane]; q = group%2 ? q>>4 : q&15;
    if (q5) q |= ((b[16+lane]>>group)&1)<<4;
    return half_at(b)*float(scale)*float(q) - half_at(b+2)*float(minv);
}
__device__ float warp_sum(float x) { for (int d=16; d>0; d>>=1) x += __shfl_down_sync(0xffffffffu,x,d); return x; }
__device__ float warp_max(float x) { for (int d=16; d>0; d>>=1) x = fmaxf(x,__shfl_down_sync(0xffffffffu,x,d)); return x; }
// One CTA per output row; all columns use the same summation tree regardless
// of batch width. The decoded weight is reused across the input rows.
template<int B> __global__ void gemv_rows(uint32_t type, const U8* w, size_t stride, int in, int out, const float* x, float* y) {
    int r = blockIdx.x, t = threadIdx.x; const U8* row = w+size_t(r)*stride;
    float a[B] = {};
    for (int j=t; j<in; j+=T) {
        float val = weight(type,row,j);
#pragma unroll
        for (int b=0;b<B;++b) a[b] = fmaf(val,x[size_t(b)*in+j],a[b]);
    }
    __shared__ float part[B][T/32];
#pragma unroll
    for (int b=0;b<B;++b) { a[b]=warp_sum(a[b]); if ((t&31)==0) part[b][t/32]=a[b]; }
    __syncthreads();
    if (t<32) {
#pragma unroll
        for (int b=0;b<B;++b) {
            float z=warp_sum(t<T/32 ? part[b][t] : 0.0f);
            if (t==0) y[size_t(b)*out+r]=z;
        }
    }
}
template<int B> __device__ void grouped_dot(const GroupedGemv& job,int r,float* part) {
    const int t=threadIdx.x;
    const U8* row=static_cast<const U8*>(job.weights)+size_t(r)*job.row_bytes;
    float a[B]={};
    for(int j=t;j<job.in;j+=T){
        float val=weight(job.type,row,j);
#pragma unroll
        for(int b=0;b<B;++b)a[b]=fmaf(val,job.x[size_t(b)*job.in+j],a[b]);
    }
#pragma unroll
    for(int b=0;b<B;++b){a[b]=warp_sum(a[b]);if((t&31)==0)part[b*(T/32)+t/32]=a[b];}
    __syncthreads();
    if(t<32){
#pragma unroll
        for(int b=0;b<B;++b){float z=warp_sum(t<T/32?part[b*(T/32)+t]:0.0f);
            if(t==0)job.y[size_t(b)*job.out+r]=z;}
    }
}
__global__ void grouped_rows(const GroupedGemv* jobs) {
    const GroupedGemv& j=jobs[blockIdx.y];const int r=blockIdx.x;
    if(r>=j.out)return; // uniform for the whole CTA
    __shared__ float part[8*(T/32)];
    switch(j.batch){
        case 1:grouped_dot<1>(j,r,part);break;case 2:grouped_dot<2>(j,r,part);break;
        case 3:grouped_dot<3>(j,r,part);break;case 4:grouped_dot<4>(j,r,part);break;
        case 5:grouped_dot<5>(j,r,part);break;case 6:grouped_dot<6>(j,r,part);break;
        case 7:grouped_dot<7>(j,r,part);break;case 8:grouped_dot<8>(j,r,part);break;
    }
}
// FP64 square accumulation follows the host reference's precision contract.
// A different reduction order can still produce small FP32 differences.
__global__ void rms_rows(const float* x,const float* w,float* y,int width,float eps){
    const int t=threadIdx.x,b=blockIdx.x;
    const float* src=x+size_t(b)*width;float* dst=y+size_t(b)*width;
    __shared__ double sum[128];double s=0;
    for(int i=t;i<width;i+=128)s+=double(src[i])*double(src[i]);
    sum[t]=s;__syncthreads();
    for(int step=64;step>0;step/=2){if(t<step)sum[t]+=sum[t+step];__syncthreads();}
    const float a=float(1.0/sqrt(sum[0]/double(width)+double(eps)));
    for(int i=t;i<width;i+=128)dst[i]=src[i]*a*w[i];
}
// Native Strata's router is softmax and supports different geometries. Keep
// MiniCPM5 selection bias separate from the sigmoid mixture weights. A small
// parallel CTA selects one rank at a time (ties go to the lower expert ID).
__global__ void route_sigmoid_rows(const float* logits,const float* bias,DeviceRoute* routes,int experts,int topk,bool normalize,float scale){
    const int t=threadIdx.x,b=blockIdx.x;
    __shared__ float prob[512],score[512],best[128];
    __shared__ int winner[128];
    __shared__ int invalid;
    if(t==0)invalid=0;
    __syncthreads();
    for(int e=t;e<experts;e+=128){
        float a=logits[size_t(b)*experts+e];
        float s=a>=0?1.0f/(1.0f+expf(-a)):expf(a)/(1.0f+expf(a));
        prob[e]=s;score[e]=s+bias[e];
        if(!isfinite(a)||!isfinite(bias[e]))atomicExch(&invalid,1);
    }
    __syncthreads();
    if(invalid){if(t==0)routes[size_t(b)*topk]={-1,0};return;}
    float sum=0;
    for(int r=0;r<topk;++r){
        float v=-CUDART_INF_F;int id=experts;
        for(int e=t;e<experts;e+=128){const float a=score[e];if(a>v||(a==v&&e<id)){v=a;id=e;}}
        best[t]=v;winner[t]=id;__syncthreads();
        for(int s=64;s>0;s/=2){if(t<s&&(best[t+s]>best[t]||(best[t+s]==best[t]&&winner[t+s]<winner[t]))){best[t]=best[t+s];winner[t]=winner[t+s];}__syncthreads();}
        if(t==0){const int e=winner[0];routes[size_t(b)*topk+r]={e,prob[e]};sum+=prob[e];score[e]=-CUDART_INF_F;}
        __syncthreads();
    }
    if(t==0){const float d=normalize?fmaxf(sum,6.103515625e-5f):1.0f;
        for(int r=0;r<topk;++r)routes[size_t(b)*topk+r].weight=routes[size_t(b)*topk+r].weight/d*scale;}
}
// Adapt the original Strata q36 group-by-expert algorithm to the MiniCPM5
// route struct and separate immutable blob pointers. No host routing needed.
__global__ void group_native_kernel(const DeviceRoute* routes,const unsigned long long* blobs,int experts,int topk,int batch,
                                   unsigned long long* ptr,int32_t* starts,int32_t* groups,int32_t* dst,int32_t* tok){
    __shared__ int cnt[512],off[512];
    for(int e=threadIdx.x;e<experts;e+=blockDim.x)cnt[e]=0;
    __syncthreads();
    for(int i=threadIdx.x;i<batch*topk;i+=blockDim.x){const int e=routes[i].id;if(e>=0&&e<experts&&blobs[e])atomicAdd(&cnt[e],1);}
    __syncthreads();
    if(threadIdx.x==0){int g=0,pos=0;
        for(int e=0;e<experts;++e){off[e]=pos;if(!cnt[e])continue;ptr[g]=blobs[e];starts[g++]=pos;pos+=cnt[e];}
        starts[g]=pos;*groups=g;
        for(int i=0;i<batch*topk;++i){const int e=routes[i].id;if(e<0||e>=experts||!blobs[e])continue;const int at=off[e]++;dst[at]=i;tok[at]=i/topk;}
    }
}
__global__ void reduce_native_kernel(float* h,const float* gpu,const float* cpu,const DeviceRoute* routes,const unsigned long long* blobs,
                                     int experts,int width,int batch,int topk,bool shared){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=batch*width)return;
    const int row=i/width,col=i%width;float sum=0;
    for(int r=0;r<topk;++r){const int j=row*topk+r,e=routes[j].id;
        if(e<0||e>=experts){h[i]=CUDART_NAN_F;return;}
        const float* part=blobs[e]?gpu:cpu;
        sum=__fadd_rn(sum,__fmul_rn(part[size_t(j)*width+col],routes[j].weight));}
    if(shared)sum=__fadd_rn(sum,gpu[size_t(batch*topk+row)*width+col]);
    h[i]=__fadd_rn(h[i],sum);
}
__global__ void gather_expert_kernel(const float* x,const int32_t* slots,float* y,int rows,int width,int batch,int topk){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=rows*width)return;
    const int slot=slots[i/width],row=slot<batch*topk?slot/topk:slot-batch*topk;
    y[i]=x[size_t(row)*width+i%width];
}
__global__ void scatter_expert_kernel(const float* x,const int32_t* slots,float* parts,int rows,int width){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<rows*width)parts[size_t(slots[i/width])*width+i%width]=x[i];
}
__global__ void reduce_expert_kernel(float* h,const float* parts,const DeviceRoute* routes,int width,int batch,int topk,bool shared){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=batch*width)return;
    const int row=i/width,col=i%width;float sum=0;
    // Match reference rank order and its non-contracted multiply/add.
    for(int r=0;r<topk;++r){const int j=row*topk+r;sum=__fadd_rn(sum,__fmul_rn(parts[size_t(j)*width+col],routes[j].weight));}
    if(shared)sum=__fadd_rn(sum,parts[size_t(batch*topk+row)*width+col]);
    h[i]=__fadd_rn(h[i],sum);
}
__global__ void residual_rows(float* x,const float* y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)x[i]+=y[i];
}
// Four independent output rows per CTA, no shared memory or CTA barriers.
// This changes only the FP32 reduction tree, not the GGUF weight values.
template<int B> __global__ void gemv_warp_rows(uint32_t type,const U8* w,size_t stride,int in,int out,const float* x,float* y) {
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    if(r>=out)return;
    const U8* row=w+size_t(r)*stride;float a[B]={};
    for(int j=lane;j<in;j+=32){
        float val=weight(type,row,j);
#pragma unroll
        for(int b=0;b<B;++b)a[b]=fmaf(val,x[size_t(b)*in+j],a[b]);
    }
#pragma unroll
    for(int b=0;b<B;++b){float v=warp_sum(a[b]);if(lane==0)y[size_t(b)*out+r]=v;}
}
// A plain Q8 activation block: a float scale and 32 signed bytes. Unlike
// GGUF Q8_1, the minimum correction below uses the sum of quantized bytes.
// This is an optional approximate arithmetic contract, not native MMVQ.
struct Act32 {float d; signed char q[32];};
static_assert(sizeof(Act32)==36,"Act32 layout");
__device__ uint32_t load4(const U8* p){
    // Q6_K has 210-byte blocks; never assume 32-bit alignment for weights.
    return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
}
__device__ int dot4(uint32_t a,uint32_t b,int c){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(int(a),int(b),c);
#else
    for(int i=0;i<4;++i)c+=int(static_cast<signed char>(a>>(8*i)))*int(static_cast<signed char>(b>>(8*i)));
    return c;
#endif
}
__global__ void quantize_act32(const float* x,Act32* q,int blocks){
    int block=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;if(block>=blocks)return;
    float a=x[size_t(block)*32+lane],amax=warp_max(fabsf(a));amax=__shfl_sync(0xffffffffu,amax,0);
    float d=amax/127.0f;int v=d>0?__float2int_rn(a/d):0;v=max(-127,min(127,v));
    q[block].q[lane]=static_cast<signed char>(v);if(lane==0)q[block].d=d;
}
// Each warp owns one output row. Each lane evaluates eight adjacent weights,
// sharing a 32-value activation block with three other lanes. Decoding the
// packed weights once serves all activation rows in the verification batch.
template<int B> __global__ void gemv_kquant_rows(uint32_t type,const U8* weights,size_t stride,int in,int out,const Act32* x,float* y){
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;if(r>=out)return;
    const U8* row=weights+size_t(r)*stride;const int g=lane/4,j=(lane%4)*8;
    const int blocks=in/256,astride=in/32;float acc[B]={};
    const int bytes=type==14?210:type==13?176:144;
    for(int k=0;k<blocks;++k){
        const U8* b=row+size_t(k)*bytes;uint32_t q0,q1;float scale,minimum;
        if(type==14){
            int half=g/4,group=g%4;
            const U8* lo=b+64*half+(group%2)*32+j;
            const U8* hi=b+128+32*half+j;
            int shift=group<2?0:4;
            q0=((load4(lo)>>shift)&0x0f0f0f0fu)|(((load4(hi)>>(2*group))&0x03030303u)<<4);
            q1=((load4(lo+4)>>shift)&0x0f0f0f0fu)|(((load4(hi+4)>>(2*group))&0x03030303u)<<4);
            scale=half_at(b+208)*float(static_cast<signed char>(b[192+8*half+2*group+j/16]));
            minimum=32.0f*scale;
        }else{
            const U8* s=b+4;int sc=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
            int mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
            const U8* qs=b+(type==13?48:16)+(g/2)*32+j;int shift=(g%2)*4;
            q0=(load4(qs)>>shift)&0x0f0f0f0fu;q1=(load4(qs+4)>>shift)&0x0f0f0f0fu;
            if(type==13){q0|=((load4(b+16+j)>>g)&0x01010101u)<<4;q1|=((load4(b+20+j)>>g)&0x01010101u)<<4;}
            scale=half_at(b)*float(sc);minimum=half_at(b+2)*float(mn);
        }
#pragma unroll
        for(int t=0;t<B;++t){
            const Act32& a=x[size_t(t)*astride+k*8+g];
            const U8* p=reinterpret_cast<const U8*>(a.q)+j;
            uint32_t a0=load4(p),a1=load4(p+4);
            int dot=dot4(q1,a1,dot4(q0,a0,0));int sum=dot4(0x01010101u,a1,dot4(0x01010101u,a0,0));
            acc[t]+=a.d*(scale*float(dot)-minimum*float(sum));
        }
    }
#pragma unroll
    for(int t=0;t<B;++t){float v=warp_sum(acc[t]);if((lane&31)==0)y[size_t(t)*out+r]=v;}
}
__global__ void swiglu_rows(float* gate,const float* up,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    float a=gate[i];float s=a>=0?1.0f/(1.0f+expf(-a)):expf(a)/(1.0f+expf(a));
    gate[i]=a*s*up[i];
}
__global__ void sigmoid_gate_rows(float* x,const float* gate,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    float a=gate[i];float s=a>=0?1.0f/(1.0f+expf(-a)):expf(a)/(1.0f+expf(a));x[i]*=s;
}
__global__ void rope_rows(float* x,int heads,int dim,int rot,int start,int n,float theta,float factor,const int32_t* position){
    if(position)start=*position;
    int i=blockIdx.x*blockDim.x+threadIdx.x,half=rot/2;
    if(i>=n*heads*half)return;
    int j=i%half,head=(i/half)%heads,b=i/(half*heads);
    float a=float(start+b)/factor*powf(theta,-2.0f*j/rot);float c=cosf(a),s=sinf(a);
    float* row=x+(size_t(b)*heads+head)*dim;float p=row[j],q=row[j+half];
    row[j]=p*c-q*s;row[j+half]=p*s+q*c;
}
__global__ void to_f16(const float* x, __half* y, int n,const int32_t* position,int width) { int i=blockIdx.x*blockDim.x+threadIdx.x; if(position)y+=size_t(*position)*width; if(i<n)y[i]=__float2half_rn(x[i]); }
__global__ void to_f32_at(const float* x,float* y,int n,const int32_t* position,int width){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[size_t(*position)*width+i]=x[i];}
// One thread owns a 32-value Q4_0 block. No unaligned half loads/stores.
__global__ void to_q4(const float* x, U8* y, int blocks,const int32_t* position,int width) {
    if(position)y+=size_t(*position)*(width/32)*18;
    int b=blockIdx.x*blockDim.x+threadIdx.x; if(b>=blocks)return;
    x+=size_t(b)*32; y+=size_t(b)*18;
    float mag=0, signed_max=0;
    for(int j=0;j<32;++j) if(fabsf(x[j])>mag){mag=fabsf(x[j]);signed_max=x[j];}
    float d=-signed_max/8.0f, inv=d!=0?1.0f/d:0.0f;
    unsigned short bits=__half_as_ushort(__float2half_rn(d)); y[0]=bits&255;y[1]=bits>>8;
    for(int j=0;j<16;++j){int a=max(0,min(15,int(x[j]*inv+8.5f)));int c=max(0,min(15,int(x[j+16]*inv+8.5f)));y[2+j]=a|(c<<4);}
}
__device__ float kv_value(int fmt,const void* ptr,size_t idx) {
    if(fmt==0)return static_cast<const float*>(ptr)[idx];
    if(fmt==1)return __half2float(static_cast<const __half*>(ptr)[idx]);
    const U8* b=static_cast<const U8*>(ptr)+(idx/32)*18;int j=int(idx%32);
    return half_at(b)*float((j<16 ? b[2+j]&15 : b[2+j-16]>>4)-8);
}
// Scores: one warp per context row, four rows per CTA. Causal visibility is
// explicit; uncommitted / rejected slots are never read.
__global__ void score_rows(int fmt,const void* k,int width,int d,int heads,int kvheads,int start,int batch,bool noncausal,int len,const float* q,float* scores,const int32_t* position) {
    if(position)start=*position;
    int qh=blockIdx.y,b=qh/heads,h=qh%heads,kh=h/(heads/kvheads);
    int t=blockIdx.x*(T/32)+threadIdx.x/32,lane=threadIdx.x&31;
    if(t>=len)return;
    int visible=noncausal?len:start+b+1; float dot=0;
    if(t<visible) {
        for(int j=lane;j<d;j+=32)dot=fmaf(q[size_t(qh)*d+j],kv_value(fmt,k,size_t(t)*width+kh*d+j),dot);
        dot=warp_sum(dot)*rsqrtf(float(d));
    } else dot=-CUDART_INF_F;
    if(lane==0)scores[size_t(qh)*len+t]=dot;
}
__global__ void softmax_value(int fmt,const void* v,int width,int d,int heads,int kvheads,int len,float* scores,float* out) {
    int qh=blockIdx.x,t=threadIdx.x,kh=(qh%heads)/(heads/kvheads);float* s=scores+size_t(qh)*len;
    __shared__ float part[T/32], total;
    float m=-CUDART_INF_F;
    for(int j=t;j<len;j+=T)m=fmaxf(m,s[j]);
    m=warp_max(m);if((t&31)==0)part[t/32]=m;
    __syncthreads();
    if(t==0){float a=part[0];for(int i=1;i<T/32;++i)a=fmaxf(a,part[i]);total=a;}
    __syncthreads();m=total;float sum=0;
    for(int j=t;j<len;j+=T){float a=expf(s[j]-m);s[j]=a;sum+=a;}
    sum=warp_sum(sum);if((t&31)==0)part[t/32]=sum;
    __syncthreads();
    if(t==0){float a=0;for(int i=0;i<T/32;++i)a+=part[i];total=1.0f/a;}
    __syncthreads();
    for(int j=t;j<d;j+=T){float a=0;for(int i=0;i<len;++i){float w=s[i];if(w!=0)a=fmaf(w,kv_value(fmt,v,size_t(i)*width+kh*d+j),a);}out[size_t(qh)*d+j]=a*total;}
}
// Adapt the existing qwen35/q36_engine.cu split-K partial/merge algorithm
// to the MiniCPM5 row-major, unrotated GGUF cache and runtime head geometry.
// Unlike the Stage-7 score buffer, each CTA stores only (m, l, weighted V)
// for its tile. A warp cooperates on each K dot for coalesced row-major reads.
template<bool MAX> __device__ float split_block_reduce(float x,float* warp_parts,float* result){
    int t=threadIdx.x;
    x=MAX?warp_max(x):warp_sum(x);
    if((t&31)==0)warp_parts[t/32]=x;
    __syncthreads();
    if(t<32){
        float a=t<T/32?warp_parts[t]:(MAX?-CUDART_INF_F:0.f);
        a=MAX?warp_max(a):warp_sum(a);
        if(t==0)*result=a;
    }
    __syncthreads();
    return *result;
}
template<int FMT,int TILE> __global__ void split_attention_part(const void* k,const void* v,int width,int d,int heads,int kvheads,
    int start,int batch,bool noncausal,const int32_t* position,int bucket,int chunks,const float* q,float* parts){
    const int qh=blockIdx.y,b=qh/heads,kh=(qh%heads)/(heads/kvheads);
    const int actual=position?*position:start;
    const int visible=noncausal?actual+batch:actual+b+1;
    const int base=blockIdx.x*TILE;
    // Uniform exits, including the padded portion of a graph bucket. The
    // merge uses the same visibility, so skipped chunks need not be cleared.
    if(base>=visible||visible>bucket||visible<=0)return;
    const int count=min(TILE,visible-base),t=threadIdx.x,lane=t&31;
    const float* query=q+size_t(qh)*d;
    __shared__ float scores[TILE],mp[T/32],lp[T/32],maximum,normalizer;
    const float scale=rsqrtf(float(d));
    // MiniCPM5's normal 128-wide head: keep one query value per lane and
    // 32-wide block in registers. Generic geometry remains supported.
    float q0=0,q1=0,q2=0,q3=0;
    if(d==128){q0=query[lane];q1=query[lane+32];q2=query[lane+64];q3=query[lane+96];}
    for(int i=t/32;i<count;i+=T/32){
        const size_t off=size_t(base+i)*width+kh*d;
        float dot=0.f;
        if(d==128){
            dot=fmaf(q0,kv_value(FMT,k,off+lane),dot);
            dot=fmaf(q1,kv_value(FMT,k,off+lane+32),dot);
            dot=fmaf(q2,kv_value(FMT,k,off+lane+64),dot);
            dot=fmaf(q3,kv_value(FMT,k,off+lane+96),dot);
        }else for(int j=lane;j<d;j+=32)dot=fmaf(query[j],kv_value(FMT,k,off+j),dot);
        dot=warp_sum(dot)*scale;
        if(lane==0)scores[i]=dot;
    }
    __syncthreads();
    float m=-CUDART_INF_F;
    for(int i=t;i<count;i+=T)m=fmaxf(m,scores[i]);
    m=split_block_reduce<true>(m,mp,&maximum);
    float l=0.f;
    for(int i=t;i<count;i+=T){const float e=expf(scores[i]-m);scores[i]=e;l+=e;}
    l=split_block_reduce<false>(l,lp,&normalizer);
    float* part=parts+(size_t(qh)*chunks+blockIdx.x)*(d+2);
    for(int j=t;j<d;j+=T){
        float a=0.f;
        for(int i=0;i<count;++i)a=fmaf(scores[i],kv_value(FMT,v,size_t(base+i)*width+kh*d+j),a);
        part[j]=a;
    }
    if(t==0){part[d]=m;part[d+1]=l;}
}
__global__ void split_attention_merge(const float* parts,int d,int heads,int start,int batch,bool noncausal,
    const int32_t* position,int bucket,int tile,int chunks,float* y){
    const int qh=blockIdx.x,b=qh/heads,t=threadIdx.x;
    const int actual=position?*position:start;
    const int visible=noncausal?actual+batch:actual+b+1;
    float* out=y+size_t(qh)*d;
    if(visible<=0||visible>bucket){for(int j=t;j<d;j+=T)out[j]=CUDART_NAN_F;return;}
    const int used=(visible+tile-1)/tile;
    const float* p=parts+size_t(qh)*chunks*(d+2);
    __shared__ float mp[T/32],lp[T/32],maximum,normalizer;
    extern __shared__ float weights[];
    float m=-CUDART_INF_F;
    for(int c=t;c<used;c+=T)m=fmaxf(m,p[size_t(c)*(d+2)+d]);
    m=split_block_reduce<true>(m,mp,&maximum);
    float l=0.f;
    for(int c=t;c<used;c+=T){const float* a=p+size_t(c)*(d+2);const float w=expf(a[d]-m);weights[c]=w;l=fmaf(w,a[d+1],l);}
    l=split_block_reduce<false>(l,lp,&normalizer);
    for(int j=t;j<d;j+=T){float a=0.f;for(int c=0;c<used;++c)a=fmaf(weights[c],p[size_t(c)*(d+2)+j],a);out[j]=a/l;}
}
template<int TILE> void launch_split_attention(int fmt,const void* k,const void* v,int width,int d,int heads,int kvheads,
    int start,int batch,bool noncausal,const int32_t* position,int bucket,const float* q,float* partials,float* y,cudaStream_t s){
    const int chunks=(bucket+TILE-1)/TILE;
    const dim3 grid(chunks,batch*heads);
#define MCP5_PART(F) split_attention_part<F,TILE><<<grid,T,0,s>>>(k,v,width,d,heads,kvheads,start,batch,noncausal,position,bucket,chunks,q,partials)
    switch(fmt){case 0:MCP5_PART(0);break;case 1:MCP5_PART(1);break;case 2:MCP5_PART(2);break;default:throw std::runtime_error("invalid split attention KV encoding");}
#undef MCP5_PART
    split_attention_merge<<<batch*heads,T,size_t(chunks)*sizeof(float),s>>>(partials,d,heads,start,batch,noncausal,position,bucket,TILE,chunks,y);
}
} // namespace
bool supported(uint32_t type) { return type==0||type==1||type==2||type==8||type==12||type==13||type==14||type==30; }
void gemv(uint32_t type,const void* w,size_t stride,int in,int out,const float* x,float* y,int b,cudaStream_t s) {
    if(!supported(type))throw std::runtime_error("unsupported CUDA weight format");
#define MCP5_GEMV(N) case N: gemv_rows<N><<<out,T,0,s>>>(type,static_cast<const U8*>(w),stride,in,out,x,y);break
    switch(b){MCP5_GEMV(1);MCP5_GEMV(2);MCP5_GEMV(3);MCP5_GEMV(4);MCP5_GEMV(5);MCP5_GEMV(6);MCP5_GEMV(7);MCP5_GEMV(8);default:throw std::runtime_error("bad CUDA matrix batch");}
#undef MCP5_GEMV
}
void gemv_warp(uint32_t type,const void* w,size_t stride,int in,int out,const float* x,float* y,int b,cudaStream_t s){
    if(!supported(type))throw std::runtime_error("unsupported CUDA weight format");
#define MCP5_WARP(N) case N: gemv_warp_rows<N><<<(out+3)/4,128,0,s>>>(type,static_cast<const U8*>(w),stride,in,out,x,y);break
    switch(b){MCP5_WARP(1);MCP5_WARP(2);MCP5_WARP(3);MCP5_WARP(4);MCP5_WARP(5);MCP5_WARP(6);MCP5_WARP(7);MCP5_WARP(8);default:throw std::runtime_error("bad CUDA matrix batch");}
#undef MCP5_WARP
}
void quantize_q8_32(const float* x,void* q,int elements,cudaStream_t s){
    if(elements<=0||elements%32)throw std::runtime_error("invalid Q8 activation width");
    int blocks=elements/32;quantize_act32<<<(blocks+3)/4,128,0,s>>>(x,static_cast<Act32*>(q),blocks);
}
void gemv_kquant(uint32_t type,const void* w,size_t stride,int in,int out,const void* q,float* y,int b,cudaStream_t s){
    if((type!=12&&type!=13&&type!=14)||in<=0||in%256||out<=0)throw std::runtime_error("invalid K-quant integer dot geometry");
#define MCP5_KDOT(N) case N: gemv_kquant_rows<N><<<(out+3)/4,128,0,s>>>(type,static_cast<const U8*>(w),stride,in,out,static_cast<const Act32*>(q),y);break
    switch(b){MCP5_KDOT(1);MCP5_KDOT(2);MCP5_KDOT(3);MCP5_KDOT(4);MCP5_KDOT(5);MCP5_KDOT(6);MCP5_KDOT(7);MCP5_KDOT(8);default:throw std::runtime_error("bad K-quant batch");}
#undef MCP5_KDOT
}
void gemv_grouped(const GroupedGemv* jobs,int n,int max_out,cudaStream_t s){
    if(n<=0||n>65535||max_out<=0)throw std::runtime_error("invalid grouped GEMV geometry");
    grouped_rows<<<dim3(max_out,n),T,0,s>>>(jobs);
}
void route_sigmoid(const float* logits,const float* bias,DeviceRoute* routes,int experts,int topk,int batch,bool normalize,float scale,cudaStream_t s){
    if(experts<1||experts>512||topk<1||topk>experts||batch<1||batch>8)throw std::runtime_error("invalid resident router geometry");
    route_sigmoid_rows<<<batch,128,0,s>>>(logits,bias,routes,experts,topk,normalize,scale);
}
void group_native_routes(const DeviceRoute* routes,const unsigned long long* blobs,int experts,int topk,int batch,
                         unsigned long long* ptr,int32_t* starts,int32_t* groups,int32_t* dst,int32_t* tok,cudaStream_t s){
    group_native_kernel<<<1,128,0,s>>>(routes,blobs,experts,topk,batch,ptr,starts,groups,dst,tok);
}
void reduce_native_rows(float* h,const float* gpu,const float* cpu,const DeviceRoute* routes,const unsigned long long* blobs,
                        int experts,int width,int batch,int topk,bool shared,cudaStream_t s){
    reduce_native_kernel<<<(batch*width+255)/256,256,0,s>>>(h,gpu,cpu,routes,blobs,experts,width,batch,topk,shared);
}
void gather_expert_rows(const float* x,const int32_t* slots,float* y,int rows,int width,int batch,int topk,cudaStream_t s){
    if(rows>0)gather_expert_kernel<<<(rows*width+255)/256,256,0,s>>>(x,slots,y,rows,width,batch,topk);
}
void scatter_expert_rows(const float* x,const int32_t* slots,float* parts,int rows,int width,cudaStream_t s){
    if(rows>0)scatter_expert_kernel<<<(rows*width+255)/256,256,0,s>>>(x,slots,parts,rows,width);
}
void reduce_expert_rows(float* h,const float* parts,const DeviceRoute* routes,int width,int batch,int topk,bool shared,cudaStream_t s){
    reduce_expert_kernel<<<(batch*width+255)/256,256,0,s>>>(h,parts,routes,width,batch,topk,shared);
}
void rms_norm(const float* x,const float* w,float* y,int width,int batch,float eps,cudaStream_t s){
    if(width<=0||batch<=0||batch>8)throw std::runtime_error("invalid CUDA RMS geometry");
    rms_rows<<<batch,128,0,s>>>(x,w,y,width,eps);
}
void residual_add(float* x,const float* y,int n,cudaStream_t s){residual_rows<<<(n+255)/256,256,0,s>>>(x,y,n);}
void swiglu(float* gate,const float* up,int n,cudaStream_t s){swiglu_rows<<<(n+255)/256,256,0,s>>>(gate,up,n);}
void sigmoid_gate(float* x,const float* gate,int n,cudaStream_t s){sigmoid_gate_rows<<<(n+255)/256,256,0,s>>>(x,gate,n);}
void rope(float* x,int heads,int dim,int rot,int start,int n,float theta,float factor,cudaStream_t s){
    if(rot<=0||rot>dim||rot%2||n<=0)throw std::runtime_error("invalid CUDA RoPE geometry");
    const int count=n*heads*(rot/2);rope_rows<<<(count+255)/256,256,0,s>>>(x,heads,dim,rot,start,n,theta,factor,nullptr);
}
void kv_store(int fmt,const float* x,void* dest,int n,cudaStream_t s){
    if(fmt==0){auto e=cudaMemcpyAsync(dest,x,size_t(n)*sizeof(float),cudaMemcpyDeviceToDevice,s);if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
    else if(fmt==1)to_f16<<<(n+255)/256,256,0,s>>>(x,static_cast<__half*>(dest),n,nullptr,0);
    else if(fmt==2&&n%32==0)to_q4<<<(n/32+127)/128,128,0,s>>>(x,static_cast<U8*>(dest),n/32,nullptr,0);
    else throw std::runtime_error("invalid CUDA KV encoding");
}
void attend(int fmt,const void* k,const void* v,int width,int d,int heads,int kvheads,int start,int batch,bool noncausal,const float* q,float* scores,float* y,cudaStream_t s){
    int len=start+batch;
    score_rows<<<dim3((len+T/32-1)/(T/32),batch*heads),T,0,s>>>(fmt,k,width,d,heads,kvheads,start,batch,noncausal,len,q,scores,nullptr);
    softmax_value<<<batch*heads,T,0,s>>>(fmt,v,width,d,heads,kvheads,len,scores,y);
}
void rope_at(float* x,int heads,int dim,int rot,const int32_t* pos,int n,float theta,float factor,cudaStream_t s){
    if(rot<=0||rot>dim||rot%2||n<=0)throw std::runtime_error("invalid graph RoPE geometry");
    const int count=n*heads*(rot/2);rope_rows<<<(count+255)/256,256,0,s>>>(x,heads,dim,rot,0,n,theta,factor,pos);
}
void kv_store_at(int fmt,const float* x,void* dest,int width,int batch,const int32_t* pos,cudaStream_t s){
    const int n=width*batch;
    if(fmt==0)to_f32_at<<<(n+255)/256,256,0,s>>>(x,static_cast<float*>(dest),n,pos,width);
    else if(fmt==1)to_f16<<<(n+255)/256,256,0,s>>>(x,static_cast<__half*>(dest),n,pos,width);
    else if(fmt==2&&width%32==0)to_q4<<<(n/32+127)/128,128,0,s>>>(x,static_cast<U8*>(dest),n/32,pos,width);
    else throw std::runtime_error("invalid graph KV encoding");
}
void attend_at(int fmt,const void* k,const void* v,int width,int d,int heads,int kvheads,const int32_t* pos,int batch,int bucket,const float* q,float* scores,float* y,cudaStream_t s){
    if(bucket<batch)throw std::runtime_error("invalid graph attention bucket");
    score_rows<<<dim3((bucket+T/32-1)/(T/32),batch*heads),T,0,s>>>(fmt,k,width,d,heads,kvheads,0,batch,false,bucket,q,scores,pos);
    softmax_value<<<batch*heads,T,0,s>>>(fmt,v,width,d,heads,kvheads,bucket,scores,y);
}
size_t split_attention_floats(int capacity,int batch,int heads,int d,int tile){
    if((tile!=128&&tile!=256&&tile!=512)||capacity<1||capacity>1048576||batch<1||batch>8||heads<1||d<1)
        throw std::runtime_error("invalid split attention workspace geometry");
    return size_t(batch)*heads*((capacity+tile-1)/tile)*(size_t(d)+2);
}
void attend_split(int fmt,const void* k,const void* v,int width,int d,int heads,int kvheads,int start,int batch,bool noncausal,
                  const int32_t* position,int bucket,int tile,const float* q,float* partials,float* y,cudaStream_t s){
    (void)split_attention_floats(bucket,batch,heads,d,tile);
    if(kvheads<1||heads%kvheads||width!=kvheads*d||batch*heads>65535||bucket<batch||(!position&&(start<0||start+batch>bucket)))
        throw std::runtime_error("invalid split attention geometry");
    // At the model's max context (524288), even tile=128 needs only 16 KiB
    // dynamic shared memory in the merge, below the default CUDA limit.
    switch(tile){
        case 128:launch_split_attention<128>(fmt,k,v,width,d,heads,kvheads,start,batch,noncausal,position,bucket,q,partials,y,s);break;
        case 256:launch_split_attention<256>(fmt,k,v,width,d,heads,kvheads,start,batch,noncausal,position,bucket,q,partials,y,s);break;
        case 512:launch_split_attention<512>(fmt,k,v,width,d,heads,kvheads,start,batch,noncausal,position,bucket,q,partials,y,s);break;
    }
}
} // namespace
