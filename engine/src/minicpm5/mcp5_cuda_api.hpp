#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
namespace strata::minicpm5::cuda_detail {
bool supported(uint32_t type);
void gemv(uint32_t type, const void* weights, size_t row_bytes, int in, int out,
          const float* x, float* y, int batch, cudaStream_t stream);
// Optional lower-launch-overhead four-output-rows/CTA FP32 dot kernel.
void gemv_warp(uint32_t type,const void* weights,size_t row_bytes,int in,int out,
               const float* x,float* y,int batch,cudaStream_t stream);
// Optional per-32 activation quantization + K-quant integer dots. Scratch is
// 36 bytes per 32 floats, naturally aligned. Not the FP32-dot reference.
void quantize_q8_32(const float* x,void* q,int elements,cudaStream_t stream);
void gemv_kquant(uint32_t type,const void* weights,size_t row_bytes,int in,int out,
                const void* q,float* y,int batch,cudaStream_t stream);
// Group descriptors refer to device memory only. A single kernel launch
// covers every resident expert, while retaining each expert's token batch.
struct GroupedGemv {
    const void* weights;
    const float* x;
    float* y;
    size_t row_bytes;
    uint32_t type;
    int in,out,batch;
};
void gemv_grouped(const GroupedGemv* device_jobs,int jobs,int max_out,cudaStream_t stream);
struct DeviceRoute { int32_t id; float weight; };
// Exact MiniCPM5 sigmoid / selection-bias contract; top-k is not a softmax.
void route_sigmoid(const float* logits,const float* bias,DeviceRoute* routes,int experts,int topk,int batch,bool normalize,float scale,cudaStream_t stream);
// Native Strata group tables, using a per-layer table of immutable expert blob
// addresses (0 = CPU expert). One group for each resident selected expert.
void group_native_routes(const DeviceRoute* routes,const unsigned long long* blobs,int experts,int topk,int batch,
                         unsigned long long* group_ptr,int32_t* starts,int32_t* groups,int32_t* dst,int32_t* tok,cudaStream_t stream);
void reduce_native_rows(float* hidden,const float* gpu_parts,const float* cpu_parts,const DeviceRoute* routes,
                        const unsigned long long* blobs,int experts,int width,int batch,int topk,bool shared,cudaStream_t stream);
void gather_expert_rows(const float* x,const int32_t* slots,float* y,int rows,int width,int batch,int topk,cudaStream_t stream);
void scatter_expert_rows(const float* x,const int32_t* slots,float* parts,int rows,int width,cudaStream_t stream);
void reduce_expert_rows(float* hidden,const float* parts,const DeviceRoute* routes,int width,int batch,int topk,bool shared,cudaStream_t stream);
void rms_norm(const float* x,const float* weights,float* y,int width,int batch,float eps,cudaStream_t stream);
void residual_add(float* x,const float* y,int elements,cudaStream_t stream);
void swiglu(float* gate,const float* up,int elements,cudaStream_t stream);
void sigmoid_gate(float* x,const float* gate,int elements,cudaStream_t stream);
void rope(float* x,int heads,int dim,int n_rot,int start,int batch,float theta,float factor,cudaStream_t stream);
// KV encoding: 0=F32, 1=F16, 2=ordinary GGUF Q4_0 (no rotation).
void kv_store(int encoding, const float* x, void* dest, int elements, cudaStream_t stream);
// Position is a device scalar, so captured graphs can replay at new positions.
void rope_at(float* x,int heads,int dim,int n_rot,const int32_t* position,int batch,float theta,float factor,cudaStream_t stream);
void kv_store_at(int encoding,const float* x,void* layer_base,int width,int batch,const int32_t* position,cudaStream_t stream);
void attend_at(int encoding,const void* k,const void* v,int width,int head_dim,int heads,int kv_heads,
               const int32_t* position,int batch,int bucket,const float* q,float* scores,float* y,cudaStream_t stream);
void attend(int encoding, const void* k, const void* v, int width, int head_dim,
            int heads, int kv_heads, int start, int batch, bool noncausal,
            const float* q, float* scores, float* y, cudaStream_t stream);
// Split-context attention, adapted from the Qwen36 partial/merge architecture.
// Workspace is shared across layers: batch * heads * ceil(capacity/tile) * (d+2) floats.
// No full score matrix. Dynamic device position is read at replay, and masked
// chunks never read stale KV or partials. Noncausal mode is for the draft block.
size_t split_attention_floats(int capacity,int batch,int heads,int head_dim,int tile);
void attend_split(int encoding,const void* k,const void* v,int width,int head_dim,int heads,int kv_heads,
                  int start,int batch,bool noncausal,const int32_t* position,int bucket,int tile,
                  const float* q,float* partials,float* y,cudaStream_t stream);
} // namespace
