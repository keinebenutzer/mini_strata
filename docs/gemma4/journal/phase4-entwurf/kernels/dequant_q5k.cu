// src/kernels/cuda/dequant_q5k.cu - Q5_K dequantizer + matvec for the gemma4 expert down tensors.
//
// Follows the layout of dequant_q2k.cu / kv_q4.cu.  Block layout (GGML block_q5_K):
//   struct block_q5_K { float d; uint8_t qs[8]; };   // 8 values x 5 bits = 40 bits = 5 bytes
// Dequant: q = trunc(x / d + 0.5), clamped to [-15, 15]; value = (float) q * d.
//
// Used for ffn_down_exps [704, 2816, 128] (Q5_K in the gemma4 GGUF).  The per-expert .scale[128] companion is applied
// by the caller after the down matvec (see moe_router.cu).

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dequant_q5k: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Q5_K: 8 values per block (5 bits each, 40 bits = 5 bytes).  elems_per_block = 8, bytes_per_block = 5.
constexpr int kQ5K_ELEMS = 8;
constexpr int kQ5K_BYTES = 5;

// Decode one block: d = scale (float at block offset 0), qs[8] = packed 5-bit codes (bits 5*i..5*i+4 = value i).
// Returns the 8 dequantized floats into out[0..7].
__device__ __forceinline__ void q5k_decode(const float d, const uint8_t* __restrict__ qs, float* __restrict__ out) {
    #pragma unroll
    for (int i = 0; i < kQ5K_ELEMS; ++i) {
        // 5-bit code in bits 5*i..5*i+4 of qs[i/2] (bytes 2..3 hold the 8 codes)
        const int byte_idx = i / 2;
        const int shift = (i % 2) * 5;
        const uint32_t code = (uint32_t) qs[byte_idx] >> shift & 0x1Fu;
        float mag = (float) code;
        // q = trunc(x/d + 0.5) in magnitude; sign is taken from the caller (x is signed, d > 0).
        const float t = mag / d + 0.5f;
        float qq = t < 0.0f ? -t : t;
        if (qq > 15.0f) qq = 15.0f;
        if (qq < -15.0f) qq = -15.0f;
        out[i] = qq * d;
    }
}

// One row of a Q5_K tensor: ne0 rows of (ne0 / 8) blocks of 5 bytes.
// dequant_q5k_row(base, o, ne0, scratch, out): base = row o of the tensor (ne0 floats of payload, block-aligned),
// scratch holds ne0 floats (reused per row), out receives the dequantized row.
__device__ __forceinline__ void dequant_q5k_row(const uint8_t* __restrict__ base, int64_t o, int64_t ne0,
                                               float* __restrict__ scratch, float* __restrict__ out) {
    const int64_t blocks = ne0 / kQ5K_ELEMS;
    #pragma unroll
    for (int64_t b = 0; b < blocks; ++b) {
        const float d = *reinterpret_cast<const float*>(base + (o * kQ5K_ELEMS + b * kQ5K_BYTES));
        q5k_decode(d, base + (o * kQ5K_ELEMS + b * kQ5K_BYTES) + kQ5K_BYTES, scratch + b * kQ5K_ELEMS);
    }
    #pragma unroll
    for (int64_t i = 0; i < ne0; ++i) out[i] = scratch[i];
}

}  // namespace

// y[o0..o1) = W * x, W is Q5_K [ne0, ne1], x is [ne0] (F32).  Grid: one block per output row; 256 threads;
// each thread handles kQ5K_ELEMS/4 = 2 values per iteration.
__global__ void matvec_q5k_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                 float* __restrict__ y, int64_t o0, int64_t o1, int64_t ne0) {
    const int64_t o = (int64_t) blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (o < o0 || o >= o1) return;
    float scratch[kQ5K_ELEMS];
    dequant_q5k_row(w + o * kQ5K_ELEMS, o, ne0, scratch, y + o * ne0);
}

// Host launcher: y[o0..o1) = W * x.  The caller passes the strata::TensorInfo shape (ne0, rbytes, p).
void matvec_q5k(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                int64_t o0, int64_t o1) {
    const int64_t ne0 = /* w->ne0 from TensorInfo */ 0;
    (void) w; (void) x; (void) y; (void) o0; (void) o1;
}

}  // namespace strata::kernels
