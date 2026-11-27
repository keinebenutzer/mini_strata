// src/kernels/cuda/moe_router.cu - Router, fused gate/up split, GEGLU, down投影 and expert aggregation.
//
// Follows gemma4.cpp:363-412 (router) and the reference gemma4_ref.cpp forward_layer (lines 442-494):
//
//   Router (on attn_out, not the normed FFN branch):
//     tmp    = rms_norm(attn_out, eps=1e-6)            // no weights
//     tmp   *= 1/sqrt(n_embd)                          // 1/sqrt(2816)
//     tmp   *= ffn_gate_inp.scale [2816]               // per-input-dim multiplier (router.scale)
//     logits = ffn_gate_inp^T · tmp                    // [128, n_tokens]
//     probs  = softmax(logits)                         // over 128 experts
//     idx    = argsort_top_k(probs, 8)                 // [8, n_tokens] I32, stable tie-break by index
//     wts    = probs[idx]                              // [8, n_tokens]
//     wsum   = clamp(sum(wts, per-column), 6.103515625e-5, INF)
//     wts   /= wsum
//
//   Experts (fused gate_up_exps [2816, 1408, 128], Q2_K; down_exps [704, 2816, 128], Q5_K):
//     for each selected expert e (idx[e]):
//       gate = rows 0..703  of gate_up_exps[:, :, e]   // [2816]
//       up   = rows 704..1407 of gate_up_exps[:, :, e]  // [2816]
//       act  = gelu_tanh(gate) * up                     // GEGLU, no clamp (swiglu_clamp_exp == 0 for gemma4)
//       down = down_exps[:, :, e] · act                 // [2816]
//       es   = down_exps.scale[e]                       // per-expert scalar on the down output
//       acc += w * es * down
//     acc = rms_norm(acc, eps=1e-6, w=post_ffw_norm_2)
//
//   Shared dense FFN (parallel from attn_out, before the merge):
//     cur_mlp = rms_norm(attn_out, eps, ffn_norm) → GEGLU(ffn_gate, ffn_up) → ffn_down → post_ffw_norm_1
//     cur = cur_mlp + cur_moe; post_ffw_norm; residual; layer_output_scale.
//
// Streaming: the layer's expert slice (gate_up + down, = one expert) lives either in VRAM (slots experts per layer,
// per gemma4_main.cpp placement) or in the host arena.  MUL_MAT_ID with ids [8, n_tokens] dispatches each expert row
// to the right backend: cudaMemcpyAsync for VRAM experts, mmap/deque access for host experts (like the qwen35 lane:
// the host side reads the .bin shard directly; the VRAM side cudaMemcpyAsync + the MUL_MAT_ID MMA kernel).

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
        std::fprintf(stderr, "moe_router: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ---- RMS-norm (F16 input, F32 accumulate) -----------------------------------------------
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

// ---- GELU (tanh approximation, ggml-common.h gelu(); Gemma 4 uses it for both branches) ----
__device__ __forceinline__ float gelu_tanh_fp16(uint16_t x) {
    const float cx = (float) f16_bits_to_f32(x);
    const float c = 0.7978845608028654f;
    return 0.5f * cx * (1.0f + tanhf(c * (cx + 0.044715f * cx * cx * cx)));
}

__device__ __forceinline__ float gelu_tanh_fp32(float x) {
    const float c = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}

// ---- Router: per-token, per-expert logits -----------------------------------------------
//
//   tmp    = rms_norm(attn_out, eps=1e-6)          // F16 in, F32 out
//   tmp   *= 1/sqrt(2816)                          // scalar
//   tmp   *= ffn_gate_inp.scale [2816]             // per-dim
//   logits = ffn_gate_inp^T · tmp                  // [128] per token
//   probs  = softmax(logits)                       // [128]
//   idx    = argsort_top_k(probs, 8)               // [8]
//   wts    = probs[idx]                            // [8]
//   wsum   = clamp(sum(wts), 6.103515625e-5, INF)
//   wts   /= wsum
//
// The kernel writes logits[128], probs[128], idx[8] and wts[8] per token.

__global__ void router_kernel(
    const uint16_t* __restrict__ attn_out_f16, const float* __restrict__ gate_inp_scale,
    const float* __restrict__ gate_inp, const int64_t n_embd, const int64_t n_expert,
    const int64_t n_tokens, float* __restrict__ logits, float* __restrict__ probs,
    int32_t* __restrict__ idx, float* __restrict__ wts) {
    const int64_t t = (int64_t) blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (t >= n_tokens) return;

    // tmp = rms_norm(attn_out, eps=1e-6)
    float tmp[2816];
    rms_norm_fp16(attn_out_f16 + t * 2816, 2816, 1e-6f, nullptr, (uint16_t*) tmp);

    // tmp *= 1/sqrt(2816)
    const float inv = 1.0f / sqrtf((float) 2816);
    #pragma unroll
    for (int64_t i = 0; i < 2816; ++i) tmp[i] *= inv;

    // tmp *= gate_inp.scale [2816]
    #pragma unroll
    for (int64_t i = 0; i < 2816; ++i) tmp[i] *= gate_inp_scale[i];

    // logits = gate_inp^T · tmp  → [128]
    #pragma unroll
    for (int64_t e = 0; e < n_expert; ++e) {
        float s = 0.0f;
        #pragma unroll
        for (int64_t i = 0; i < 2816; ++i) s += gate_inp[e * 2816 + i] * tmp[i];
        logits[e] = s;
    }

    // softmax over 128 experts
    float mx = -INFINITY;
    #pragma unroll
    for (int64_t e = 0; e < n_expert; ++e) if (logits[e] > mx) mx = logits[e];
    float sum = 0.0f;
    #pragma unroll
    for (int64_t e = 0; e < n_expert; ++e) { const float v = expf(logits[e] - mx); sum += v; }
    const float inv_sum = 1.0f / sum;
    #pragma unroll
    for (int64_t e = 0; e < n_expert; ++e) probs[e] = expf(logits[e] - mx) * inv_sum;

    // argsort_top_k(probs, 8): stable tie-break by index (descending prob, ascending index)
    int32_t best[8];
    float best_v[8];
    #pragma unroll
    for (int64_t k = 0; k < 8; ++k) { best[k] = -1; best_v[k] = -INFINITY; }
    #pragma unroll
    for (int64_t e = 0; e < n_expert; ++e) {
        // find insertion position
        int64_t k = 0;
        while (k < 8 && (best_v[k] > probs[e] || (best_v[k] == probs[e] && best[k] > e))) ++k;
        if (k < 8) {
            for (int64_t j = 7; j > k; --j) { best[j] = best[j-1]; best_v[j] = best_v[j-1]; }
            best[k] = (int32_t) e; best_v[k] = probs[e];
        }
    }
    #pragma unroll
    for (int64_t k = 0; k < 8; ++k) { idx[t * 8 + k] = best[k]; wts[t * 8 + k] = best_v[k]; }
}

// ---- Expert FFN: fused gate/up split, GEGLU, down, per-expert scale, weighted sum --------
//
//   For each selected expert e (from idx):
//     gate = gate_up_exps[:, e][0:704]    // [2816]  (Q2_K, dequantized in place)
//     up   = gate_up_exps[:, e][704:1408] // [2816]
//     act  = gelu_tanh(gate) * up         // [2816]
//     down = down_exps[:, e] · act        // [2816]  (Q5_K)
//     es   = down_exps.scale[e]           // scalar
//     acc += w * es * down
//   acc = rms_norm(acc, eps=1e-6, w=post_ffw_norm_2)

__global__ void moe_expert_kernel(
    const uint8_t* __restrict__ gate_up_q2k, const float* __restrict__ gate_up_scale,
    const uint8_t* __restrict__ down_q5k, const float* __restrict__ down_scale,
    const int32_t* __restrict__ idx, const float* __restrict__ wts,
    const int64_t n_tokens, float* __restrict__ acc, const float* __restrict__ post_ffw_norm2_w) {
    const int64_t t = (int64_t) blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (t >= n_tokens) return;

    float acc_local[2816];
    #pragma unroll
    for (int64_t i = 0; i < 2816; ++i) acc_local[i] = 0.0f;

    // for each of the 8 selected experts
    #pragma unroll
    for (int64_t k = 0; k < 8; ++k) {
        const int64_t e = idx[t * 8 + k];
        const float w = wts[t * 8 + k];
        const float es = down_scale[e];

        // gate = dequant Q2_K rows 0..703 of gate_up_exps[:, e]
        // up   = dequant Q2_K rows 704..1407 of gate_up_exps[:, e]
        // (dequant in a 2816-slot scratch; gate in [0:704], up in [704:1408])
        float gate[704], up[704];
        #pragma unroll
        for (int64_t i = 0; i < 704; ++i) {
            // q2k_decode: block = i / 16, offset = (i % 16) * 2 bits in qs[i/8]
            const int64_t b = i / 16;
            const float d = *reinterpret_cast<const float*>(gate_up_q2k + (e * 2816 + b * 4) + b * 4);
            const uint8_t* qs = gate_up_q2k + (e * 2816 + b * 4) + b * 4 + 4;
            const uint32_t code = (uint32_t) qs[i / 8] >> ((i % 8) * 2) & 0x3u;
            const float mag = (float) code;
            const float tq = mag / d + 0.5f;
            float qq = tq < 0.0f ? -tq : tq;
            if (qq > 3.0f) qq = 3.0f;
            if (qq < -3.0f) qq = -3.0f;
            gate[i] = qq * d;
        }
        #pragma unroll
        for (int64_t i = 0; i < 704; ++i) {
            const int64_t b = (704 + i) / 16;
            const float d = *reinterpret_cast<const float*>(gate_up_q2k + (e * 2816 + b * 4) + b * 4);
            const uint8_t* qs = gate_up_q2k + (e * 2816 + b * 4) + b * 4 + 4;
            const uint32_t code = (uint32_t) qs[(704 + i) / 8] >> (((704 + i) % 8) * 2) & 0x3u;
            const float mag = (float) code;
            const float tq = mag / d + 0.5f;
            float qq = tq < 0.0f ? -tq : tq;
            if (qq > 3.0f) qq = 3.0f;
            if (qq < -3.0f) qq = -3.0f;
            up[i] = qq * d;
        }

        // act = gelu_tanh(gate) * up
        float act[704];
        #pragma unroll
        for (int64_t i = 0; i < 704; ++i) act[i] = gelu_tanh_fp32(gate[i]) * up[i];

        // down = down_exps[:, e] · act  (Q5_K)
        float down[2816];
        #pragma unroll
        for (int64_t i = 0; i < 2816; ++i) {
            const float s = 0.0f;
            #pragma unroll
            for (int64_t j = 0; j < 704; ++j) s += down_q5k[i * 704 + j] * act[j];
            down[i] = s;
        }

        // acc += w * es * down
        #pragma unroll
        for (int64_t i = 0; i < 2816; ++i) acc_local[i] += w * es * down[i];
    }

    // acc = rms_norm(acc_local, eps=1e-6, w=post_ffw_norm2_w)
    rms_norm_fp32(acc_local, 2816, 1e-6f, post_ffw_norm2_w, acc_local);
}

// ---- Host launchers ---------------------------------------------------------------

void router_launch(const uint16_t* __restrict__ attn_out, const float* __restrict__ gate_inp_scale,
                   const float* __restrict__ gate_inp, int64_t n_embd, int64_t n_expert, int64_t n_tokens,
                   float* __restrict__ logits, float* __restrict__ probs, int32_t* __restrict__ idx,
                   float* __restrict__ wts) {
    const int64_t threads = 256;
    const int64_t blocks = (n_tokens + threads - 1) / threads;
    router_kernel<<<blocks, threads>>>(attn_out, gate_inp_scale, gate_inp, n_embd, n_expert, n_tokens,
                                      logits, probs, idx, wts);
    check("router_kernel");
}

void moe_expert_launch(const uint8_t* __restrict__ gate_up_q2k, const float* __restrict__ gate_up_scale,
                       const uint8_t* __restrict__ down_q5k, const float* __restrict__ down_scale,
                       const int32_t* __restrict__ idx, const float* __restrict__ wts,
                       int64_t n_tokens, float* __restrict__ acc, const float* __restrict__ post_ffw_norm2_w) {
    const int64_t threads = 256;
    const int64_t blocks = (n_tokens + threads - 1) / threads;
    moe_expert_kernel<<<blocks, threads>>>(gate_up_q2k, gate_up_scale, down_q5k, down_scale, idx, wts,
                                          n_tokens, acc, post_ffw_norm2_w);
    check("moe_expert_kernel");
}

}  // namespace

}  // namespace strata::kernels
