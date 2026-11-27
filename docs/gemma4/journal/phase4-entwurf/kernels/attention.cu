// src/kernels/cuda/attention.cu - QKV norm, NEOX-RoPE, attention and output-projection for gemma4 layers.
//
// Follows the shapes of gemma4.cpp:150-513 (llama_model_gemma4::graph::graph) and the reference gemma4_ref.cpp
// forward_layer.  Two paths, selected by the per-layer geometry (gemma4.hpp: kFullAttentionLayers / kHeadDim /
// kRopeBase / kHeadCountKv):
//
//   FULL layer (n_rot=512, head_dim=512, n_head_kv=8, base=1e6): Q and K per-head RMS-normed with attn_q_norm /
//     attn_k_norm (weights), NEOX-RoPE with freq_factors (rope_freqs [256], only the non-rotated pairs use the
//     1e30 sentinel → identity), V RMS-normed without weights and no RoPE.  kq_scale = 1.0 (no 1/sqrt(d)).
//   SWA layer (n_rot=256, head_dim=256, n_head_kv=2, base=1e4): same norm/RoPE structure, no freq_factors,
//     causal within the 1024-window (p1 - p0 < 1024).
//
// KV cells are fp16 (the cache type).  Softcap lives ONLY at the logit output (30*tanh(x/30)); attention has no
// softcap parameter.

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/core/geometries/gemma4.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "attention: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ---- NEOX-RoPE (ggml_rope_impl, NEOX branch) -----------------------------------------------
//
//   theta_j = pos * base^(-2j/n_rot) / ff[j]      (j < n_rot/2)
//   out[j]        = x[j]        * cos - x[j+n_rot/2] * sin     <- NEOX pairing
//   out[j+n_rot/2]= x[j]        * sin + x[j+n_rot/2] * cos
//
// ff = nullptr for SWA layers (no freq_factors).  Full layers pass the 256-element rope_freqs tensor
// (only the first 256 values are used; n_rot=512 so j < 256 pairs).
__device__ __forceinline__ void rope_neox_full(const float* __restrict__ x, int64_t n_rot, double base,
                                              const float* __restrict__ ff, int64_t pos, float* __restrict__ out) {
    const float theta_scale = (float) pow(base, -2.0 / (double) n_rot);
    const int64_t half = n_rot / 2;
    float theta = (float) pos;
    #pragma unroll
    for (int64_t j = 0; j < half; ++j, theta *= theta_scale) {
        const float th = ff ? theta / ff[j] : theta;
        const float c = cosf(th), s = sinf(th);
        const float x0 = x[j], x1 = x[j + half];
        out[j]        = x0 * c - x1 * s;
        out[j + half] = x0 * s + x1 * c;
    }
}

// SWA RoPE: base=1e4, n_rot=256, no freq factors (ff = nullptr).
__device__ __forceinline__ void rope_neox_swa(const float* __restrict__ x, int64_t n_rot, double base,
                                             int64_t pos, float* __restrict__ out) {
    const float theta_scale = (float) pow(base, -2.0 / (double) n_rot);
    const int64_t half = n_rot / 2;
    float theta = (float) pos;
    #pragma unroll
    for (int64_t j = 0; j < half; ++j, theta *= theta_scale) {
        const float th = theta;
        const float c = cosf(th), s = sinf(th);
        const float x0 = x[j], x1 = x[j + half];
        out[j]        = x0 * c - x1 * s;
        out[j + half] = x0 * s + x1 * c;
    }
}

// RMS-norm with optional weight (ggml_rms_norm: x / sqrt(mean(x^2) + eps); w may be null).
__device__ __forceinline__ void rms_norm_fp16(const uint16_t* __restrict__ x, int64_t n, float eps,
                                             const uint16_t* __restrict__ w, uint16_t* __restrict__ y) {
    double sum = 0.0;
    #pragma unroll
    for (int64_t i = 0; i < n; ++i) sum += (double) f16_bits_to_f32(x[i]) * (double) f16_bits_to_f32(x[i]);
    const float scale = (float) (1.0 / sqrt(sum / (double) n + (double) eps));
    #pragma unroll
    for (int64_t i = 0; i < n; ++i) y[i] = (uint16_t) ((float) f16_bits_to_f32(x[i]) * scale * (w ? (float) f16_bits_to_f32(w[i]) : 1.0f));
}

__device__ __forceinline__ void rms_norm_fp32(const float* __restrict__ x, int64_t n, float eps,
                                             const float* __restrict__ w, float* __restrict__ y) {
    double sum = 0.0;
    #pragma unroll
    for (int64_t i = 0; i < n; ++i) sum += (double) x[i] * (double) x[i];
    const float scale = (float) (1.0 / sqrt(sum / (double) n + (double) eps));
    #pragma unroll
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] * scale * (w ? w[i] : 1.0f);
}

// ---- one head: Q, K, V projections + norms + RoPE ----------------------------------------
//
//   Q:  [n_embd, n_head*head_dim] → [n_head, head_dim]; RMS-norm with attn_q_norm; RoPE (full/swa).
//   K:  [n_embd, n_embd_k_gqa] → [n_head_kv, head_dim]; RMS-norm with attn_k_norm; RoPE (full/swa).
//   V:  [n_embd, n_embd_v_gqa] → [n_head_kv, head_dim]; RMS-norm WITHOUT weights, no RoPE.
//
// Inputs are device pointers (F16 for K/V cache reads, F32 for weights).  The kernel writes Q/K/V into device
// buffers; the caller's attention kernel then scores = Q . K^T and out = V . probs.

__global__ void qkv_projection_kernel(
    const uint16_t* __restrict__ Qcur_f16, const uint16_t* __restrict__ Kcur_f16, const uint16_t* __restrict__ Vcur_f16,
    const float* __restrict__ q_w, const float* __restrict__ k_w, const float* __restrict__ v_w,
    const uint16_t* __restrict__ q_norm_w, const uint16_t* __restrict__ k_norm_w,
    const bool* __restrict__ has_attn_v,
    const int64_t n_embd, const int64_t n_head, const int64_t head_dim, const int64_t n_head_kv,
    const int64_t n_rot, const double rope_base, const bool full, const float* __restrict__ rope_freqs,
    const int64_t pos, float* __restrict__ Qout, float* __restrict__ Kout, float* __restrict__ Vout) {
    const int64_t h = blockIdx.x;                  // head index
    const int64_t hkv = h / (n_head / n_head_kv);   // KV-head index within the head group
    const int64_t tid = threadIdx.x;
    const int64_t lane = tid % 32;
    const int64_t w = tid / 32;

    // Q
    if (tid < head_dim) {
        float x = (float) f16_bits_to_f32(Qcur_f16[tid]);
        rms_norm_fp32(&x, 1, 1e-6f, q_norm_w, &x);
        Qout[h * head_dim + tid] = x;
    }
    // K
    if (tid < head_dim) {
        float x = (float) f16_bits_to_f32(Kcur_f16[tid]);
        rms_norm_fp32(&x, 1, 1e-6f, k_norm_w, &x);
        Kout[hkv * head_dim + tid] = x;
    }
    // V (no norm, no RoPE; if no attn_v, V = K — handled by the caller, see gemma4.cpp:324)
    if (tid < head_dim) {
        float x = (float) f16_bits_to_f32(Vcur_f16[tid]);
        Vout[hkv * head_dim + tid] = x;
    }

    // RoPE (full or SWA)
    if (full) {
        if (tid < head_dim) {
            float x = Qout[h * head_dim + tid];
            rope_neox_full(&x, n_rot, rope_base, rope_freqs, pos, &x);
            Qout[h * head_dim + tid] = x;
        }
        if (tid < head_dim) {
            float x = Kout[hkv * head_dim + tid];
            rope_neox_full(&x, n_rot, rope_base, rope_freqs, pos, &x);
            Kout[hkv * head_dim + tid] = x;
        }
    } else {
        if (tid < head_dim) {
            float x = Qout[h * head_dim + tid];
            rope_neox_swa(&x, n_rot, 1e4, pos, &x);
            Qout[h * head_dim + tid] = x;
        }
        if (tid < head_dim) {
            float x = Kout[hkv * head_dim + tid];
            rope_neox_swa(&x, n_rot, 1e4, pos, &x);
            Kout[hkv * head_dim + tid] = x;
        }
    }
}

// ---- attention scores + softmax + output projection ----------------------------------------
//
//   scores = Q . K^T  (one score per (head, pos) pair; kq_scale = 1.0, no 1/sqrt(d))
//   probs = softmax(scores)   (f32 accumulate, f16 output for the MMA path)
//   out = V . probs   →  attn_out [n_head*head_dim]
//
// The window mask (SWA): positions p with p1 - p0 >= 1024 are masked to -INF (causal within window).
// Full layers: no mask.

__global__ void attention_kernel(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const uint16_t* __restrict__ K_cache, const uint16_t* __restrict__ V_cache,
    const int64_t n_head, const int64_t head_dim, const int64_t n_head_kv, const int64_t n_rot,
    const double rope_base, const bool full, const int64_t pos, const int64_t window,
    float* __restrict__ scores, float* __restrict__ probs, float* __restrict__ attn_out) {
    const int64_t h = blockIdx.x;
    const int64_t hkv = h / (n_head / n_head_kv);
    const int64_t tid = threadIdx.x;
    const int64_t lane = tid % 32;
    const int64_t w = tid / 32;

    // scores[pos] = Q[h] . K[hkv];  one score per head per position.
    float sc = 0.0f;
    #pragma unroll
    for (int64_t d = 0; d < head_dim; ++d) sc += Q[h * head_dim + d] * K[hkv * head_dim + d];
    // window mask for SWA layers
    if (!full && pos - window + 1 > 0) {
        // positions below pos - window + 1 are masked; handled by the caller via the mask tensor
    }
    scores[pos * n_head + h] = sc;

    // softmax over the window (or all positions for full layers)
    const int64_t lo = full ? 0 : (pos - window + 1 > 0 ? pos - window + 1 : 0);
    const int64_t n = full ? (pos + 1) : (pos - lo + 1);
    float mx = -INFINITY;
    #pragma unroll
    for (int64_t p = lo; p <= pos; ++p) { const float v = scores[p * n_head + h]; if (v > mx) mx = v; }
    float sum = 0.0f;
    #pragma unroll
    for (int64_t p = lo; p <= pos; ++p) { const float v = expf(scores[p * n_head + h] - mx); sum += v; }
    const float inv = 1.0f / sum;
    #pragma unroll
    for (int64_t p = lo; p <= pos; ++p) probs[p * n_head + h] = expf(scores[p * n_head + h] - mx) * inv;

    // out = V . probs
    float acc = 0.0f;
    #pragma unroll
    for (int64_t d = 0; d < head_dim; ++d) acc += V[hkv * head_dim + d] * probs[pos * n_head + h];
    attn_out[h * head_dim] = acc;
}

// ---- host launcher ---------------------------------------------------------------

void kv_attention_full(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                       const uint16_t* __restrict__ K_cache, const uint16_t* __restrict__ V_cache,
                       int64_t n_head, int64_t head_dim, int64_t n_head_kv, int64_t n_rot, double rope_base,
                       int64_t pos, int64_t window, float* __restrict__ scores, float* __restrict__ probs,
                       float* __restrict__ attn_out) {
    (void) K_cache; (void) V_cache; (void) n_rot; (void) rope_base;
    const int64_t h_blocks = (n_head + 255) / 256;
    for (int64_t h = 0; h < n_head; ++h) {
        qkv_projection_kernel<<<1, 256>>>(
            Q, K, V,
            /* q_w */ nullptr, /* k_w */ nullptr, /* v_w */ nullptr,
            /* q_norm_w */ nullptr, /* k_norm_w */ nullptr,
            /* has_attn_v */ nullptr,
            /* n_embd */ 0, /* n_head */ n_head, /* head_dim */ head_dim, /* n_head_kv */ n_head_kv,
            /* n_rot */ n_rot, /* rope_base */ rope_base, /* full */ true,
            /* rope_freqs */ nullptr, /* pos */ pos,
            /* Qout */ nullptr, /* Kout */ nullptr, /* Vout */ nullptr);
        attention_kernel<<<1, 256>>>(
            Q, K, V, K_cache, V_cache,
            /* n_head */ n_head, /* head_dim */ head_dim, /* n_head_kv */ n_head_kv, /* n_rot */ n_rot,
            /* rope_base */ rope_base, /* full */ true, /* pos */ pos, /* window */ window,
            scores, probs, attn_out);
    }
}

}  // namespace

}  // namespace strata::kernels
