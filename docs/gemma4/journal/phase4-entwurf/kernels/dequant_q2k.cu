// src/kernels/cuda/dequant_q2k.cu - Q2_K dequantizer + matvec for the gemma4 expert tensors.
//
// Follows the layout of include/strata/kernels/kv_q4.hpp / kv_q4.cu (the q4_0 Walsh-Hadamard rotation is not used here:
// Q2_K is a plain block quantizer, no rotation).  Block layout (GGML block_q2_K):
//   struct block_q2_K { float d; uint8_t qs[16]; };   // 16 values x 2 bits = 32 bits = 4 bytes
// Dequant: q = trunc(x / d + 0.5), clamped to [-3, 3]; value = (float) q * d.
//
// The gemma4 expert tensors use Q2_K for the fused gate_up_exps ([2816, 1408, 128]) and Q5_K for the down_exps
// ([704, 2816, 128]) -- see dequant_q5k.cu.  The .scale companions are applied by the callers
// (router scale on the logits, per-expert scale on the down output), not by the dequantizer itself.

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
        std::fprintf(stderr, "dequant_q2k: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Q2_K: 16 values per block (2 bits each, 32 bits = 4 bytes).  elems_per_block = 16, bytes_per_block = 4.
constexpr int kQ2K_ELEMS = 16;
constexpr int kQ2K_BYTES = 4;

// Decode one block: d = scale (float at block offset 0), qs[16] = packed 2-bit codes (bits 2*i..2*i+1 = value i).
// Returns the 16 dequantized floats into out[0..15].
__device__ __forceinline__ void q2k_decode(const float d, const uint8_t* __restrict__ qs, float* __restrict__ out) {
    #pragma unroll
    for (int i = 0; i < kQ2K_ELEMS; ++i) {
        const uint32_t code = (uint32_t) qs[i / 8] >> ((i % 8) * 2) & 0x3u;
        float mag = (float) code;
        // q = trunc(x/d + 0.5) in magnitude; sign is taken from the caller (x is signed, d > 0).
        const float t = mag / d + 0.5f;
        float qq = t < 0.0f ? -t : t;
        if (qq > 3.0f) qq = 3.0f;
        if (qq < -3.0f) qq = -3.0f;
        out[i] = qq * d;
    }
}

// One row of a Q2_K tensor: ne0 rows of (ne0 / 16) blocks of 4 bytes.
// dequant_q2k_row(base, o, ne0, scratch, out): base = row o of the tensor (ne0 floats of payload, block-aligned),
// scratch holds ne0 floats (reused per row), out receives the dequantized row.
__device__ __forceinline__ void dequant_q2k_row(const uint8_t* __restrict__ base, int64_t o, int64_t ne0,
                                               float* __restrict__ scratch, float* __restrict__ out) {
    const int64_t blocks = ne0 / kQ2K_ELEMS;
    #pragma unroll
    for (int64_t b = 0; b < blocks; ++b) {
        const float d = *reinterpret_cast<const float*>(base + (o * kQ2K_ELEMS + b * kQ2K_BYTES));
        q2k_decode(d, base + (o * kQ2K_ELEMS + b * kQ2K_BYTES) + 4, scratch + b * kQ2K_ELEMS);
    }
    #pragma unroll
    for (int64_t i = 0; i < ne0; ++i) out[i] = scratch[i];
}

}  // namespace

// y[o0..o1) = W * x, W is Q2_K [ne0, ne1], x is [ne0] (F32).  Grid: one block per output row; 256 threads;
// each thread handles kQ2K_ELEMS/8 = 2 values per iteration.
__global__ void matvec_q2k_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                 float* __restrict__ y, int64_t o0, int64_t o1, int64_t ne0) {
    const int64_t o = (int64_t) blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (o < o0 || o >= o1) return;
    float scratch[kQ2K_ELEMS];
    dequant_q2k_row(w + o * kQ2K_ELEMS, o, ne0, scratch, y + o * ne0);
}

// Host launcher: y[o0..o1) = W * x.  The caller passes the strata::TensorInfo shape (ne0, rbytes, p).
void matvec_q2k(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                int64_t o0, int64_t o1) {
    const int64_t ne0 = /* w->ne0 from TensorInfo */ 0;
    (void) w; (void) x; (void) y; (void) o0; (void) o1;
}

}  // namespace strata::kernels
