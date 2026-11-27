// gemma4_lpar.cu — Welle 4b: Schicht-fuer-Schicht-GPU-Forward eines Decode-Schritts
// mit Paritaet gegen die CPU-Referenz (Arithmetik wortlich aus gemma4_fwd.hpp).
//
//   M1: eine SWA-Schicht GPU vs CPU   (Attention 8x256, attn_v, RoPE 1e4)
//   M2: eine FULL-Schicht GPU vs CPU  (Attention 2x512, V=rohe K-Projektion, RoPE 1e6, rope_freqs)
//   M3: alle 30 Schichten im Strom + output_norm + lm_head (token_embd, gebunden) + Softcap
//       -> Logits gegen den CPU-Logitdump p3_q_hallo.bin (cos_lp >= 0.99 + Argmax-Match)
//
// Dichte Projektionen GPU: iq_mmvq (Typen 2/8/10/12) bzw. native_mmvq (Typ 14 = Q6_K,
// fehlt in STRATA_MMVQ_FMTS; verlangt expliziten nicht-null Stream).  Experten:
// iq_mmvq(10) gate_up-Slice, iq_mmvq(2) down-Slice.  Aktivierungen: quantize_q8_1_rows
// (x MUSS Geratezeiger sein — Fallstrick aus 4a).  Gewichte pro Schicht hochladen, cudaFree.
//
// Bau (CMakeLists unangetastet, Vorbild gemma4_kpar.cu):
//   nvcc -O2 -arch=sm_86 -std=c++17 -Iengine/include \
//        engine/src/gemma4/kernels/gemma4_lpar.cu \
//        build-gemma-gpu/libstrata_kernels.a build-gemma-gpu/libstrata_quant.a \
//        -o gemma4_lpar -lcudart
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

namespace K = strata::kernels;
namespace Q = strata::quant;

static const char* DIR = "/work/hermes/home/.hermes/cache/scratch/gemma4k";
static const char* GGUF = "/workspace/hermes/gemma-4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf";
static const char* DUMP = "/work/hermes/home/.hermes/cache/scratch/gemma4ref/p3_q_hallo.bin";

// Geometrie: verifiziert durch gemma4_manifest.py -> geometry.json
static const int N_EMBD = 2816, N_LAYERS = 30, N_VOCAB = 262144, N_HEAD = 16;
static const int HD_FULL = 512, HD_SWA = 256;
static const double ROPE_FULL = 1e6, ROPE_SWA = 1e4;
static const int N_EXPERT = 128, N_EXPERT_USED = 8, NFF_EXPERT = 704, NFF_SHARED = 2112;
static const int WINDOW = 1024;
static const double RMS_EPS = 1e-6, SOFTCAP = 30.0;
static const int HEAD_KV[N_LAYERS] = {8, 8, 8, 8, 8, 2, 8, 8, 8, 8, 8, 2, 8, 8, 8, 8, 8, 2,
                                      8, 8, 8, 8, 8, 2, 8, 8, 8, 8, 8, 2};
static const int IS_SWA[N_LAYERS] = {1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0,
                                     1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0};
// "Hallo Welt"-Lauf: Prompt [2, 45890, 30335], dann greedy 4 Decode-Tokens
static const long long SEQ_HALLO[7] = {2, 45890, 30335, 236888, 108, 236769, 20470};

static int hd_of(int l) { return IS_SWA[l] ? HD_SWA : HD_FULL; }

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { fprintf(stderr, "CUDA %s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}
static void vram(const char* tag) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
        fprintf(stderr, "[vram %s] frei %.1f MiB / gesamt %.1f MiB\n", tag, free_b / 1048576.0, total_b / 1048576.0);
}

// ---------------- Manifest ----------------
struct TInfo { int type; int64_t ne0, ne1, ne2, off, nvals; };
static std::map<std::string, TInfo> manifest;
static FILE* gfile = nullptr;

static void load_manifest() {
    char path[512];
    snprintf(path, sizeof(path), "%s/manifest.tsv", DIR);
    FILE* f = fopen(path, "r");
    if (!f) { fprintf(stderr, "manifest.tsv fehlt — erst gemma4_manifest.py laufen lassen\n"); exit(1); }
    char line[1024];
    while (fgets(line, sizeof(line), f)) {
        char name[256]; int type; long long ne0, ne1, ne2, off, nv;
        if (sscanf(line, "%255s\t%d\t%lld\t%lld\t%lld\t%lld\t%lld", name, &type, &ne0, &ne1, &ne2, &off, &nv) == 7)
            manifest[name] = TInfo{type, ne0, ne1, ne2, off, nv};
    }
    fclose(f);
}
static TInfo& tinfo(const std::string& n) {
    auto it = manifest.find(n);
    if (it == manifest.end()) { fprintf(stderr, "Tensor fehlt im Manifest: %s\n", n.c_str()); exit(1); }
    return it->second;
}
static std::vector<uint8_t> read_bytes(long long off, long long bytes) {
    std::vector<uint8_t> buf((size_t)bytes);
    if (fseeko(gfile, (off_t)off, SEEK_SET) != 0) { fprintf(stderr, "seek %lld\n", off); exit(1); }
    if (fread(buf.data(), 1, (size_t)bytes, gfile) != (size_t)bytes) { fprintf(stderr, "read %lld\n", off); exit(1); }
    return buf;
}
static std::vector<uint8_t> read_tensor(const std::string& n) {
    TInfo& t = tinfo(n);
    return read_bytes(t.off, (long long)Q::row_bytes(t.type, t.ne0) * t.ne1 * t.ne2);
}
// Eine Expertscheibe (plane e) aus einem [ne0, ne1, n_experts]-Tensor
static std::vector<uint8_t> read_expert_slice(const std::string& n, int e) {
    TInfo& t = tinfo(n);
    long long plane = (long long)Q::row_bytes(t.type, t.ne0) * t.ne1;
    return read_bytes(t.off + (long long)e * plane, plane);
}

// ---------------- CPU-Referenz-Arithmetik (wortlich aus gemma4_fwd.hpp) ----------------
static uint16_t f32_to_f16_bits(float v) {
    uint32_t x; memcpy(&x, &v, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t e = (int32_t)((x >> 23) & 0xFF) - 127;
    uint32_t mant = x & 0x7FFFFF;
    if (((x >> 23) & 0xFF) == 0xFF) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0));
    if (e > 15) return (uint16_t)(sign | (v > 65504.0f ? 0x7BFFu : 0xFBFFu));
    if (e >= -14) return (uint16_t)(sign | (uint32_t)((e + 15) << 10) | (mant >> 13) + ((mant & 0x1000) ? 1u : 0u));
    if (e < -24) return (uint16_t)sign;
    const int shift = -14 - e;
    uint32_t h = mant | 0x800000u;
    return (uint16_t)(sign | (h >> (13 + shift)) + ((h >> (12 + shift)) & 1u));
}
static float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    const uint32_t e = (h >> 10) & 0x1F, m = h & 0x3FF;
    uint32_t out;
    if (e == 0) out = m == 0 ? sign : (1039u << 23) | (m << 13);
    else if (e == 31) out = sign | 0x7F800000u | (m << 13);
    else out = sign | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &out, 4);
    return f;
}
static float dot_f32(const float* a, const float* b, int n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0; int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}
static void rms_norm_cpu(const float* x, const float* w, float* y, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += (double)x[i] * (double)x[i];
    const float scale = (float)(1.0 / sqrt(sum / (double)n + (double)RMS_EPS));
    if (w) { for (int i = 0; i < n; ++i) y[i] = x[i] * scale * w[i]; }
    else   { for (int i = 0; i < n; ++i) y[i] = x[i] * scale; }
}
static void rope_neox_cpu(float* v, int n_rot, double base, const float* ff, long long pos) {
    const float theta_scale = (float)pow(base, -2.0 / (double)n_rot);
    const int half = n_rot / 2;
    float theta = (float)pos;
    for (int j = 0; j < half; ++j, theta *= theta_scale) {
        const float th = ff ? theta / ff[j] : theta;
        const float c = cosf(th), s = sinf(th);
        const float x0 = v[j], x1 = v[j + half];
        v[j] = x0 * c - x1 * s;
        v[j + half] = x0 * s + x1 * c;
    }
}
static float gelu_tanh(float x) {
    const float c = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}
static void softmax_cpu(const float* x, float* y, int n) {
    float mx = -INFINITY;
    for (int i = 0; i < n; ++i) if (x[i] > mx) mx = x[i];
    double sum = 0.0;
    for (int i = 0; i < n; ++i) { y[i] = expf(x[i] - mx); sum += y[i]; }
    const float inv = (float)(1.0 / sum);
    for (int i = 0; i < n; ++i) y[i] *= inv;
}
// ggml_argsort_top_k + Renormalisierung, wortlich wie fwd.hpp (partial_sort, Clamp 6.103515625e-5)
static void topk_renorm_cpu(const float* probs, int* idx, float* wts) {
    std::vector<int> v(N_EXPERT);
    for (int i = 0; i < N_EXPERT; ++i) v[(size_t)i] = i;
    std::partial_sort(v.begin(), v.begin() + N_EXPERT_USED, v.end(),
                      [&](int a, int b) { return probs[a] > probs[b]; });
    float wsum = 0.0f;
    for (int i = 0; i < N_EXPERT_USED; ++i) { idx[i] = v[(size_t)i]; wts[i] = probs[v[(size_t)i]]; wsum += wts[i]; }
    if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
    for (int i = 0; i < N_EXPERT_USED; ++i) wts[i] /= wsum;
}
static void matvec_cpu(int type, const uint8_t* w, const float* x, float* y, int n_in, int n_out) {
    if (type == 0) {
        for (int r = 0; r < n_out; ++r) y[r] = dot_f32(x, (const float*)w + (size_t)r * n_in, n_in);
        return;
    }
    std::vector<float> row((size_t)n_in);
    const size_t rb = Q::row_bytes(type, n_in);
    for (int r = 0; r < n_out; ++r) {
        if (!Q::dequant_row((Q::Type)type, w + (size_t)r * rb, row.data(), n_in)) {
            fprintf(stderr, "dequant_row Typ %d nicht unterstuetzt\n", type); exit(1);
        }
        y[r] = dot_f32(x, row.data(), n_in);
    }
}

// ---------------- GPU-Kernels (Paritaets-Arithmetik wie oben) ----------------
__device__ __forceinline__ uint16_t f32_to_f16_bits_d(float v) {
    uint32_t x; memcpy(&x, &v, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t e = (int32_t)((x >> 23) & 0xFF) - 127;
    uint32_t mant = x & 0x7FFFFF;
    if (((x >> 23) & 0xFF) == 0xFF) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0));
    if (e > 15) return (uint16_t)(sign | (v > 65504.0f ? 0x7BFFu : 0xFBFFu));
    if (e >= -14) return (uint16_t)(sign | (uint32_t)((e + 15) << 10) | (mant >> 13) + ((mant & 0x1000) ? 1u : 0u));
    if (e < -24) return (uint16_t)sign;
    const int shift = -14 - e;
    uint32_t h = mant | 0x800000u;
    return (uint16_t)(sign | (h >> (13 + shift)) + ((h >> (12 + shift)) & 1u));
}
__device__ __forceinline__ float f16_bits_to_f32_d(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    const uint32_t e = (h >> 10) & 0x1F, m = h & 0x3FF;
    uint32_t out;
    if (e == 0) out = m == 0 ? sign : (1039u << 23) | (m << 13);
    else if (e == 31) out = sign | 0x7F800000u | (m << 13);
    else out = sign | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &out, 4);
    return f;
}
__device__ __forceinline__ float gelu_tanh_d(float x) {
    const float c = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}

__global__ void rms_norm_k(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                           int n, float eps) {
    __shared__ double ss[256];
    double s = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += (double)x[i] * (double)x[i];
    ss[threadIdx.x] = s;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) ss[threadIdx.x] += ss[threadIdx.x + o];
        __syncthreads();
    }
    const float scale = (float)(1.0 / sqrt(ss[0] / (double)n + (double)eps));
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * scale * (w ? w[i] : 1.0f);
}
__global__ void rope_k(float* __restrict__ v, int n_rot, float theta_scale, const float* __restrict__ ff, int pos) {
    if (threadIdx.x != 0) return;
    v += blockIdx.x * n_rot;
    const int half = n_rot / 2;
    float theta = (float)pos;
    for (int j = 0; j < half; ++j, theta *= theta_scale) {
        const float th = ff ? theta / ff[j] : theta;
        const float c = cosf(th), s = sinf(th);
        const float x0 = v[j], x1 = v[j + half];
        v[j] = x0 * c - x1 * s;
        v[j + half] = x0 * s + x1 * c;
    }
}
__global__ void kv_store_k(const float* __restrict__ kraw, const float* __restrict__ vraw,
                           float* __restrict__ kk, float* __restrict__ kv, int hd) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hd) return;
    kk[d] = f16_bits_to_f32_d(f32_to_f16_bits_d(kraw[d]));
    kv[d] = f16_bits_to_f32_d(f32_to_f16_bits_d(vraw[d]));
}
#define CAPMAX 16
__global__ void attn_decode_k(const float* __restrict__ q, const float* __restrict__ kk,
                              const float* __restrict__ kv, float* __restrict__ out,
                              int n_head, int n_head_kv, int hd, int cap, int lo, int pos) {
    __shared__ float sm[CAPMAX * 2];
    const int h = blockIdx.x;
    const int hkv = h / (n_head / n_head_kv);
    const float* qh = q + h * hd;
    const int np = pos - lo + 1;
    if (threadIdx.x < np) {
        const float* kp = kk + ((hkv * cap + lo + threadIdx.x) * hd);
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int i = 0;
        for (; i + 4 <= hd; i += 4) {
            s0 += qh[i] * kp[i]; s1 += qh[i + 1] * kp[i + 1];
            s2 += qh[i + 2] * kp[i + 2]; s3 += qh[i + 3] * kp[i + 3];
        }
        for (; i < hd; ++i) s0 += qh[i] * kp[i];
        sm[threadIdx.x] = (s0 + s1) + (s2 + s3);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int p = 0; p < np; ++p) mx = fmaxf(mx, sm[p]);
        double sum = 0;
        for (int p = 0; p < np; ++p) { sm[np + p] = expf(sm[p] - mx); sum += sm[np + p]; }
        const float inv = (float)(1.0 / sum);
        for (int p = 0; p < np; ++p) sm[np + p] *= inv;
    }
    __syncthreads();
    float* oh = out + h * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float acc = 0;
        for (int p = 0; p < np; ++p) acc += sm[np + p] * kv[((hkv * cap + lo + p) * hd) + d];
        oh[d] = acc;
    }
}
__global__ void gelu_mul_k(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = gelu_tanh_d(a[i]) * b[i];
}
__global__ void add_k(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}
__global__ void scale_scalar_k(const float* __restrict__ a, float* __restrict__ y, int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] * s;
}
__global__ void router_scale_k(const float* __restrict__ a, const float* __restrict__ s, float* __restrict__ y,
                               int n, float inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] * s[i] * inv;
}
// acc[i] += w * es * d[i]  (es = Skalar down_exps.scale[e], w = renormiertes Router-Gewicht)
__global__ void acc_expert_k(float* __restrict__ acc, const float* __restrict__ d, float w, float es, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) acc[i] += w * es * d[i];
}
__global__ void softcap_k(const float* __restrict__ x, float* __restrict__ y, int n, float inv_cap, float cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = cap * tanhf(x[i] * inv_cap);
}
__global__ void gemv_f32_k(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                           int n_in, int n_out) {
    const int r = blockIdx.x * 4 + threadIdx.y;
    if (r >= n_out) return;
    const float* w = W + (size_t)r * n_in;
    float s = 0;
    for (int i = threadIdx.x; i < n_in; i += 32) s += w[i] * x[i];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (threadIdx.x == 0) y[r] = s;
}

// ---------------- GPU-Seite ----------------
static cudaStream_t g_stream = nullptr;

static void gpu_matvec(int type, const void* w, const void* xq, float* y, int n_in, int n_out) {
    if (type == 14) K::native_mmvq(14, w, xq, y, n_in, n_out, 1, (void*)g_stream);
    else K::iq_mmvq(type, w, xq, y, n_in, n_out, 1, nullptr);
}

struct Dev {
    float *inp, *cur, *tmp, *acc, *act, *router, *scores;
    float *q, *kraw, *vraw, *attn;
    float *kvK, *kvV;                 // [nkv][cap][hd]
    float *a2112, *b2112, *act2112;
    float *guout, *eact, *edown;
    float *normw, *scalew, *ropeff, *gatew;
    uint8_t *xq, *actq, *eactq, *attnq, *act2112q;
    float *logits, *chunk;
};
static Dev D;

static void* xalloc(size_t n) { void* p = nullptr; ck(cudaMalloc(&p, n), "malloc"); return p; }
static void upload(const float* host, float* dev, int n) { ck(cudaMemcpy(dev, host, (size_t)n * 4, cudaMemcpyHostToDevice), "upload"); }
static void upload_b(const uint8_t* host, void* dev, size_t bytes) { ck(cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice), "upload_b"); }
static void download(const float* dev, float* host, int n) { ck(cudaMemcpy(host, dev, (size_t)n * 4, cudaMemcpyDeviceToHost), "download"); }

static void rms_norm_gpu(const float* x, const float* w, float* y, int n) {
    rms_norm_k<<<1, 256>>>(x, w, y, n, (float)RMS_EPS);
}
static int g_dbg = 0;
#define LCK do{ cudaError_t e_ = cudaGetLastError(); if (e_ != cudaSuccess) { fprintf(stderr, "KERNEL-LAUNCH-FEHLER @%d: %s\n", __LINE__, cudaGetErrorString(e_)); exit(2); } }while(0)
static void dbg(const char* tag, const float* dev, int n = 4) {
    if (!g_dbg) return;
    float h[8]; if (n > 8) n = 8;
    ck(cudaMemcpy(h, dev, (size_t)n * 4, cudaMemcpyDeviceToHost), "dbg");
    fprintf(stderr, "  [dbg] %-22s:", tag);
    for (int i = 0; i < n; ++i) fprintf(stderr, " %.6g", h[i]);
    fprintf(stderr, "\n");
}
static void quant_rows(const float* x, void* q, int cols) { K::quantize_q8_1_rows(x, 1, cols, q, nullptr); }

static void dev_init(int cap) {
    D.inp = (float*)xalloc(N_EMBD * 4);
    D.cur = (float*)xalloc(N_EMBD * 4);
    D.tmp = (float*)xalloc(N_EMBD * 4);
    D.acc = (float*)xalloc(N_EMBD * 4);
    D.act = (float*)xalloc(N_EMBD * 4);
    D.router = (float*)xalloc(N_EMBD * 4);
    D.scores = (float*)xalloc(N_EXPERT * 4);
    D.q = (float*)xalloc(N_HEAD * HD_FULL * 4);
    D.kraw = (float*)xalloc(8 * HD_FULL * 4);
    D.vraw = (float*)xalloc(8 * HD_FULL * 4);
    D.attn = (float*)xalloc(N_HEAD * HD_FULL * 4);
    D.kvK = (float*)xalloc(30 * 8 * cap * HD_FULL * 4);
    D.kvV = (float*)xalloc(30 * 8 * cap * HD_FULL * 4);
    D.a2112 = (float*)xalloc(NFF_SHARED * 4);
    D.b2112 = (float*)xalloc(NFF_SHARED * 4);
    D.act2112 = (float*)xalloc(NFF_SHARED * 4);
    D.guout = (float*)xalloc(2 * NFF_EXPERT * 4);
    D.eact = (float*)xalloc(NFF_EXPERT * 4);
    D.edown = (float*)xalloc(N_EMBD * 4);
    D.normw = (float*)xalloc(N_EMBD * 4);
    D.scalew = (float*)xalloc(N_EMBD * 4);
    D.ropeff = (float*)xalloc(HD_FULL * 4);
    D.gatew = (float*)xalloc((size_t)N_EXPERT * N_EMBD * 4);
    D.xq = (uint8_t*)xalloc((N_EMBD / 32) * 36);
    D.actq = (uint8_t*)xalloc((N_EMBD / 32) * 36);
    D.eactq = (uint8_t*)xalloc((NFF_EXPERT / 32) * 36);
    D.attnq = (uint8_t*)xalloc((N_HEAD * HD_FULL / 32) * 36);
    D.act2112q = (uint8_t*)xalloc((NFF_SHARED / 32) * 36);
    D.logits = (float*)xalloc(N_VOCAB * 4);
    D.chunk = (float*)xalloc(8192 * 4);
    ck(cudaStreamCreate(&g_stream), "stream");
}

// Eine Schicht GPU-Decode.  pos = KV-Position; top_ids/top_wts = Router-Auswahl (renormiert).
static void forward_layer_gpu(int l, int pos, int cap, int* top_ids, float* top_wts) {
    const bool swa = IS_SWA[l] != 0;
    const int hd = swa ? HD_SWA : HD_FULL;
    const int nkv = HEAD_KV[l];
    const double base = swa ? ROPE_SWA : ROPE_FULL;
    const float theta_scale = (float)pow(base, -2.0 / (double)hd);
    const std::string P = "blk." + std::to_string(l) + ".";
    // KV-Cache pro Schicht (Schichten ueberschreiben sich sonst gegenseitig)
    float* kvk = D.kvK + (size_t)l * 8 * cap * HD_FULL;
    float* kvv = D.kvV + (size_t)l * 8 * cap * HD_FULL;

    // ---- attn_norm -> cur; quantisieren ----
    upload_b(read_tensor(P + "attn_norm.weight").data(), D.normw, N_EMBD * 4);
    rms_norm_gpu(D.inp, D.normw, D.cur, N_EMBD);
    quant_rows(D.cur, D.xq, N_EMBD);
    dbg("cur(attn_norm)", D.cur); LCK;

    // ---- Q ----
    {
        auto w = read_tensor(P + "attn_q.weight");
        void* dw = xalloc(w.size()); upload_b(w.data(), dw, w.size());
        gpu_matvec(tinfo(P + "attn_q.weight").type, dw, D.xq, D.q, N_EMBD, N_HEAD * hd);
        dbg("q raw", D.q); LCK;
        cudaFree(dw);
    }
    upload_b(read_tensor(P + "attn_q_norm.weight").data(), D.normw, hd * 4);
    for (int h = 0; h < N_HEAD; ++h) rms_norm_gpu(D.q + h * hd, D.normw, D.q + h * hd, hd);
    rope_k<<<N_HEAD, 1>>>(D.q, hd, theta_scale, swa ? nullptr : D.ropeff, pos);
    dbg("q roped h0", D.q); dbg("q roped h1", D.q + hd); LCK;

    // ---- K und V ----
    {
        auto w = read_tensor(P + "attn_k.weight");
        void* dw = xalloc(w.size()); upload_b(w.data(), dw, w.size());
        gpu_matvec(8, dw, D.xq, D.kraw, N_EMBD, nkv * hd);
        dbg("kraw", D.kraw); LCK;
        cudaFree(dw);
    }
    if (manifest.count(P + "attn_v.weight")) {
        auto w = read_tensor(P + "attn_v.weight");
        void* dw = xalloc(w.size()); upload_b(w.data(), dw, w.size());
        gpu_matvec(8, dw, D.xq, D.vraw, N_EMBD, nkv * hd);
        cudaFree(dw);
    } else {
        ck(cudaMemcpy(D.vraw, D.kraw, (size_t)nkv * hd * 4, cudaMemcpyDeviceToDevice), "v=k");
    }
    upload_b(read_tensor(P + "attn_k_norm.weight").data(), D.normw, hd * 4);
    for (int h = 0; h < nkv; ++h) {
        rms_norm_gpu(D.kraw + h * hd, D.normw, D.kraw + h * hd, hd);
        rms_norm_gpu(D.vraw + h * hd, nullptr, D.vraw + h * hd, hd);
        rope_k<<<1, 1>>>(D.kraw + h * hd, hd, theta_scale, swa ? nullptr : D.ropeff, pos);
        kv_store_k<<<(hd + 255) / 256, 256>>>(D.kraw + h * hd, D.vraw + h * hd,
                                              kvk + ((h * cap + pos) * hd), kvv + ((h * cap + pos) * hd), hd);
    }

    // ---- Attention ----
    const int lo = swa ? std::max(0, pos - WINDOW + 1) : 0;
    attn_decode_k<<<N_HEAD, 256>>>(D.q, kvk, kvv, D.attn, N_HEAD, nkv, hd, cap, lo, pos);
    dbg("attn", D.attn); dbg("kvK pos0", kvk); dbg("kvV pos0", kvv); LCK;

    // ---- wo, post_attention_norm, Residual ----
    quant_rows(D.attn, D.attnq, N_HEAD * hd);
    {
        auto w = read_tensor(P + "attn_output.weight");
        void* dw = xalloc(w.size()); upload_b(w.data(), dw, w.size());
        gpu_matvec(tinfo(P + "attn_output.weight").type, dw, D.attnq, D.cur, N_HEAD * hd, N_EMBD);
        if (l == 5 && pos == 0) vram("M3-Spitze attn_output(FULL)");
        dbg("cur(wo)", D.cur); LCK;
        cudaFree(dw);
    }
    upload_b(read_tensor(P + "post_attention_norm.weight").data(), D.normw, N_EMBD * 4);
    rms_norm_gpu(D.cur, D.normw, D.tmp, N_EMBD);
    add_k<<<(N_EMBD + 255) / 256, 256>>>(D.tmp, D.inp, D.tmp, N_EMBD);
    dbg("tmp+resid", D.tmp); LCK;

    // ---- dichte FFN-Schiene ----
    upload_b(read_tensor(P + "ffn_norm.weight").data(), D.normw, N_EMBD * 4);
    rms_norm_gpu(D.tmp, D.normw, D.cur, N_EMBD);
    quant_rows(D.cur, D.xq, N_EMBD);
    {
        auto w = read_tensor(P + "ffn_gate.weight");
        void* dw = xalloc(w.size()); upload_b(w.data(), dw, w.size());
        gpu_matvec(10, dw, D.xq, D.a2112, N_EMBD, NFF_SHARED);
        cudaFree(dw);
    }
    {
        auto w = read_tensor(P + "ffn_up.weight");
        void* dw = xalloc(w.size()); upload_b(w.data(), dw, w.size());
        gpu_matvec(10, dw, D.xq, D.b2112, N_EMBD, NFF_SHARED);
        cudaFree(dw);
    }
    gelu_mul_k<<<(NFF_SHARED + 255) / 256, 256>>>(D.a2112, D.b2112, D.act2112, NFF_SHARED);
    quant_rows(D.act2112, D.act2112q, NFF_SHARED);
    {
        auto w = read_tensor(P + "ffn_down.weight");
        void* dw = xalloc(w.size()); upload_b(w.data(), dw, w.size());
        gpu_matvec(2, dw, D.act2112q, D.cur, NFF_SHARED, N_EMBD);
        cudaFree(dw);
    }
    upload_b(read_tensor(P + "post_ffw_norm_1.weight").data(), D.normw, N_EMBD * 4);
    rms_norm_gpu(D.cur, D.normw, D.cur, N_EMBD);
    dbg("cur(dense)", D.cur); LCK;

    // ---- MoE: Eingabe-Norm, Router ----
    upload_b(read_tensor(P + "pre_ffw_norm_2.weight").data(), D.normw, N_EMBD * 4);
    rms_norm_gpu(D.tmp, D.normw, D.act, N_EMBD);
    quant_rows(D.act, D.actq, N_EMBD);

    rms_norm_gpu(D.tmp, nullptr, D.router, N_EMBD);
    upload_b(read_tensor(P + "ffn_gate_inp.scale").data(), D.scalew, N_EMBD * 4);
    const float inv = 1.0f / sqrtf((float)N_EMBD);
    router_scale_k<<<(N_EMBD + 255) / 256, 256>>>(D.router, D.scalew, D.router, N_EMBD, inv);
    {
        auto w = read_tensor(P + "ffn_gate_inp.weight");   // F32 [2816,128]
        upload_b(w.data(), D.gatew, (size_t)N_EXPERT * N_EMBD * 4);
        gemv_f32_k<<<(N_EXPERT + 3) / 4, dim3(32, 4)>>>(D.gatew, D.router, D.scores, N_EMBD, N_EXPERT);
    }
    std::vector<float> scores(N_EXPERT);
    download(D.scores, scores.data(), N_EXPERT);
    std::vector<float> probs(N_EXPERT);
    softmax_cpu(scores.data(), probs.data(), N_EXPERT);
    topk_renorm_cpu(probs.data(), top_ids, top_wts);
    dbg("scores", D.scores, 8);

    // ---- Experten: Scheibe fuer Scheibe, nach Gebrauch frei ----
    ck(cudaMemset(D.acc, 0, N_EMBD * 4), "memset acc");
    auto dn_scale = read_tensor(P + "ffn_down_exps.scale");   // F32 [128]
    for (int ei = 0; ei < N_EXPERT_USED; ++ei) {
        const int e = top_ids[ei];
        auto gu = read_expert_slice(P + "ffn_gate_up_exps.weight", e);
        void* dgu = xalloc(gu.size()); upload_b(gu.data(), dgu, gu.size());
        if (l == 5 && pos == 0 && ei == 0) vram("M3-Spitze Experte gu+dn");
        K::iq_mmvq(10, dgu, D.actq, D.guout, N_EMBD, 2 * NFF_EXPERT, 1, nullptr);
        cudaFree(dgu);
        gelu_mul_k<<<(NFF_EXPERT + 255) / 256, 256>>>(D.guout, D.guout + NFF_EXPERT, D.eact, NFF_EXPERT);
        quant_rows(D.eact, D.eactq, NFF_EXPERT);
        auto dn = read_expert_slice(P + "ffn_down_exps.weight", e);
        void* ddn = xalloc(dn.size()); upload_b(dn.data(), ddn, dn.size());
        K::iq_mmvq(2, ddn, D.eactq, D.edown, NFF_EXPERT, N_EMBD, 1, nullptr);
        cudaFree(ddn);
        const float es = ((const float*)dn_scale.data())[e];
        acc_expert_k<<<(N_EMBD + 255) / 256, 256>>>(D.acc, D.edown, top_wts[ei], es, N_EMBD);
    }

    upload_b(read_tensor(P + "post_ffw_norm_2.weight").data(), D.normw, N_EMBD * 4);
    rms_norm_gpu(D.acc, D.normw, D.acc, N_EMBD);
    add_k<<<(N_EMBD + 255) / 256, 256>>>(D.cur, D.acc, D.cur, N_EMBD);
    upload_b(read_tensor(P + "post_ffw_norm.weight").data(), D.normw, N_EMBD * 4);
    rms_norm_gpu(D.cur, D.normw, D.cur, N_EMBD);
    add_k<<<(N_EMBD + 255) / 256, 256>>>(D.cur, D.tmp, D.cur, N_EMBD);
    auto os = read_tensor(P + "layer_output_scale.weight");
    scale_scalar_k<<<(N_EMBD + 255) / 256, 256>>>(D.cur, D.inp, N_EMBD, ((const float*)os.data())[0]);
    dbg("acc", D.acc); dbg("inp(final)", D.inp); LCK;
}

// ---------------- Vergleichsstatistik ----------------
struct Stats { long bitwise; double max_abs, max_rel, cos; };
static Stats cmp(const float* a, const float* b, int n) {
    Stats s{0, 0.0, 0.0, 0.0};
    double da = 0, db = 0, dd = 0;
    for (int i = 0; i < n; ++i) {
        if (memcmp(&a[i], &b[i], 4) == 0) ++s.bitwise;
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > s.max_abs) s.max_abs = d;
        double m = fabs((double)b[i]);
        if (m > 1e-12) { double r = d / m; if (r > s.max_rel) s.max_rel = r; }
        da += (double)a[i] * a[i]; db += (double)b[i] * b[i]; dd += (double)a[i] * b[i];
    }
    s.cos = dd / (sqrt(da) * sqrt(db) + 1e-300);
    return s;
}
static std::string fmt_ids(const int* ids) {
    std::string s;
    for (int i = 0; i < N_EXPERT_USED; ++i) { if (i) s += ","; s += std::to_string(ids[i]); }
    return s;
}

// ---------------- CPU-Referenz einer Schicht (fuer M1/M2) ----------------
struct CpuLayer {
    std::vector<uint8_t> attn_norm, post_attn_norm, attn_q, attn_q_norm, attn_k, attn_v, attn_k_norm, attn_out;
    std::vector<uint8_t> ffn_norm, ffn_gate, ffn_up, ffn_down, post_ffw_norm, post_ffw_norm_1, post_ffw_norm_2, pre_ffw_norm_2;
    std::vector<uint8_t> gate_inp, gate_inp_scale, gu_exps, dn_exps, dn_scale, out_scale;
    std::vector<float> kvK, kvV;   // [nkv][cap][hd]
};
static std::vector<float> g_ropeff;   // rope_freqs.weight [256] F32

static CpuLayer load_cpu_layer(int l, int cap) {
    const std::string P = "blk." + std::to_string(l) + ".";
    CpuLayer C;
    C.attn_norm = read_tensor(P + "attn_norm.weight");
    C.post_attn_norm = read_tensor(P + "post_attention_norm.weight");
    C.attn_q = read_tensor(P + "attn_q.weight");
    C.attn_q_norm = read_tensor(P + "attn_q_norm.weight");
    C.attn_k = read_tensor(P + "attn_k.weight");
    if (manifest.count(P + "attn_v.weight")) C.attn_v = read_tensor(P + "attn_v.weight");
    C.attn_k_norm = read_tensor(P + "attn_k_norm.weight");
    C.attn_out = read_tensor(P + "attn_output.weight");
    C.ffn_norm = read_tensor(P + "ffn_norm.weight");
    C.ffn_gate = read_tensor(P + "ffn_gate.weight");
    C.ffn_up = read_tensor(P + "ffn_up.weight");
    C.ffn_down = read_tensor(P + "ffn_down.weight");
    C.post_ffw_norm = read_tensor(P + "post_ffw_norm.weight");
    C.post_ffw_norm_1 = read_tensor(P + "post_ffw_norm_1.weight");
    C.post_ffw_norm_2 = read_tensor(P + "post_ffw_norm_2.weight");
    C.pre_ffw_norm_2 = read_tensor(P + "pre_ffw_norm_2.weight");
    C.gate_inp = read_tensor(P + "ffn_gate_inp.weight");
    C.gate_inp_scale = read_tensor(P + "ffn_gate_inp.scale");
    C.gu_exps = read_tensor(P + "ffn_gate_up_exps.weight");
    C.dn_exps = read_tensor(P + "ffn_down_exps.weight");
    C.dn_scale = read_tensor(P + "ffn_down_exps.scale");
    C.out_scale = read_tensor(P + "layer_output_scale.weight");
    const int nkv = HEAD_KV[l], hd = hd_of(l);
    C.kvK.assign((size_t)nkv * cap * hd, 0.f);
    C.kvV.assign((size_t)nkv * cap * hd, 0.f);
    return C;
}
static void forward_layer_cpu(int l, long long pos, int cap, CpuLayer& C, float* inp,
                              int* top_ids, float* top_wts, std::vector<float>& attn_out_o) {
    const bool swa = IS_SWA[l] != 0;
    const int hd = swa ? HD_SWA : HD_FULL;
    const int nkv = HEAD_KV[l];
    const double base = swa ? ROPE_SWA : ROPE_FULL;
    const std::string P = "blk." + std::to_string(l) + ".";
    std::vector<float> cur(N_EMBD), q((size_t)N_HEAD * hd), kraw((size_t)nkv * hd), vraw((size_t)nkv * hd),
        attn((size_t)N_HEAD * hd), tmp(N_EMBD), acc(N_EMBD, 0.f), act(N_EMBD), router(N_EMBD),
        scores(N_EXPERT), probs(N_EXPERT), a(std::max(NFF_SHARED, NFF_EXPERT)), b(std::max(NFF_SHARED, NFF_EXPERT)),
        eact(NFF_EXPERT), edown(N_EMBD);

    rms_norm_cpu(inp, (const float*)C.attn_norm.data(), cur.data(), N_EMBD);
    if (g_dbg) fprintf(stderr, "  [cpu] cur(attn_norm)        : %.6g %.6g %.6g %.6g\n", cur[0], cur[1], cur[2], cur[3]);
    matvec_cpu(tinfo(P + "attn_q.weight").type, C.attn_q.data(), cur.data(), q.data(), N_EMBD, N_HEAD * hd);
    if (g_dbg) fprintf(stderr, "  [cpu] q raw                 : %.6g %.6g %.6g %.6g\n", q[0], q[1], q[2], q[3]);
    for (int h = 0; h < N_HEAD; ++h) {
        float* vh = q.data() + h * hd;
        rms_norm_cpu(vh, (const float*)C.attn_q_norm.data(), vh, hd);
        rope_neox_cpu(vh, hd, base, swa ? nullptr : g_ropeff.data(), pos);
    }
    if (g_dbg) fprintf(stderr, "  [cpu] q roped h0/h1         : %.6g %.6g %.6g %.6g | %.6g %.6g %.6g %.6g\n",
                       q[0], q[1], q[2], q[3], q[hd], q[hd + 1], q[hd + 2], q[hd + 3]);
    matvec_cpu(8, C.attn_k.data(), cur.data(), kraw.data(), N_EMBD, nkv * hd);
    if (g_dbg) fprintf(stderr, "  [cpu] kraw                  : %.6g %.6g %.6g %.6g\n", kraw[0], kraw[1], kraw[2], kraw[3]);
    if (!C.attn_v.empty()) matvec_cpu(8, C.attn_v.data(), cur.data(), vraw.data(), N_EMBD, nkv * hd);
    else memcpy(vraw.data(), kraw.data(), sizeof(float) * (size_t)(nkv * hd));
    for (int h = 0; h < nkv; ++h) {
        float* kh = kraw.data() + h * hd;
        rms_norm_cpu(kh, (const float*)C.attn_k_norm.data(), kh, hd);
        rope_neox_cpu(kh, hd, base, swa ? nullptr : g_ropeff.data(), pos);
        float* vh = vraw.data() + h * hd;
        rms_norm_cpu(vh, nullptr, vh, hd);
        float* kd = C.kvK.data() + ((size_t)h * cap + pos) * hd;
        float* vd = C.kvV.data() + ((size_t)h * cap + pos) * hd;
        for (int d = 0; d < hd; ++d) kd[d] = f16_bits_to_f32(f32_to_f16_bits(kh[d]));
        for (int d = 0; d < hd; ++d) vd[d] = f16_bits_to_f32(f32_to_f16_bits(vh[d]));
    }
    const int lo = swa ? std::max(0, (int)pos - WINDOW + 1) : 0;
    const int ratio = N_HEAD / nkv;
    for (int h = 0; h < N_HEAD; ++h) {
        const int hkv = h / ratio;
        const float* qh = q.data() + h * hd;
        std::vector<float> sc((size_t)(pos + 1)), pr((size_t)(pos + 1));
        for (int p = lo; p <= pos; ++p) sc[p - lo] = dot_f32(qh, C.kvK.data() + ((size_t)hkv * cap + p) * hd, hd);
        softmax_cpu(sc.data(), pr.data(), pos - lo + 1);
        float* oh = attn.data() + h * hd;
        for (int p = lo; p <= pos; ++p) {
            const float* vp = C.kvV.data() + ((size_t)hkv * cap + p) * hd;
            const float w = pr[p - lo];
            for (int d = 0; d < hd; ++d) oh[d] += w * vp[d];
        }
    }
    attn_out_o = attn;  // Attention-Ausgang vor wo (GPU-Vergleichswert D.attn)
    matvec_cpu(tinfo(P + "attn_output.weight").type, C.attn_out.data(), attn.data(), cur.data(), N_HEAD * hd, N_EMBD);
    rms_norm_cpu(cur.data(), (const float*)C.post_attn_norm.data(), tmp.data(), N_EMBD);
    for (int i = 0; i < N_EMBD; ++i) tmp[i] += inp[i];

    rms_norm_cpu(tmp.data(), (const float*)C.ffn_norm.data(), cur.data(), N_EMBD);
    matvec_cpu(10, C.ffn_gate.data(), cur.data(), a.data(), N_EMBD, NFF_SHARED);
    matvec_cpu(10, C.ffn_up.data(), cur.data(), b.data(), N_EMBD, NFF_SHARED);
    for (int i = 0; i < NFF_SHARED; ++i) act[i] = gelu_tanh(a[i]) * b[i];
    matvec_cpu(2, C.ffn_down.data(), act.data(), cur.data(), NFF_SHARED, N_EMBD);
    rms_norm_cpu(cur.data(), (const float*)C.post_ffw_norm_1.data(), cur.data(), N_EMBD);

    rms_norm_cpu(tmp.data(), (const float*)C.pre_ffw_norm_2.data(), act.data(), N_EMBD);
    rms_norm_cpu(tmp.data(), nullptr, router.data(), N_EMBD);
    {
        const float inv = 1.0f / sqrtf((float)N_EMBD);
        const float* sc = (const float*)C.gate_inp_scale.data();
        for (int i = 0; i < N_EMBD; ++i) router[i] *= sc[i] * inv;
    }
    matvec_cpu(0, C.gate_inp.data(), router.data(), scores.data(), N_EMBD, N_EXPERT);
    if (g_dbg) fprintf(stderr, "  [cpu] scores[0..7]          : %.6g %.6g %.6g %.6g %.6g %.6g %.6g %.6g\n",
                       scores[0], scores[1], scores[2], scores[3], scores[4], scores[5], scores[6], scores[7]);
    softmax_cpu(scores.data(), probs.data(), N_EXPERT);
    topk_renorm_cpu(probs.data(), top_ids, top_wts);

    const long long gu_plane = (long long)Q::row_bytes(10, N_EMBD) * (2 * NFF_EXPERT);
    const long long dn_plane = (long long)Q::row_bytes(2, NFF_EXPERT) * N_EMBD;
    for (int ei = 0; ei < N_EXPERT_USED; ++ei) {
        const int e = top_ids[ei];
        const uint8_t* gu = C.gu_exps.data() + (size_t)e * gu_plane;
        const uint8_t* dn = C.dn_exps.data() + (size_t)e * dn_plane;
        matvec_cpu(10, gu, act.data(), a.data(), N_EMBD, NFF_EXPERT);
        matvec_cpu(10, gu + (size_t)NFF_EXPERT * Q::row_bytes(10, N_EMBD), act.data(), b.data(), N_EMBD, NFF_EXPERT);
        for (int i = 0; i < NFF_EXPERT; ++i) eact[i] = gelu_tanh(a[i]) * b[i];
        matvec_cpu(2, dn, eact.data(), edown.data(), NFF_EXPERT, N_EMBD);
        const float es = ((const float*)C.dn_scale.data())[e];
        const float w = top_wts[ei];
        for (int i = 0; i < N_EMBD; ++i) acc[i] += w * es * edown[i];
    }
    rms_norm_cpu(acc.data(), (const float*)C.post_ffw_norm_2.data(), acc.data(), N_EMBD);
    for (int i = 0; i < N_EMBD; ++i) cur[i] = cur[i] + acc[i];
    rms_norm_cpu(cur.data(), (const float*)C.post_ffw_norm.data(), cur.data(), N_EMBD);
    for (int i = 0; i < N_EMBD; ++i) cur[i] += tmp[i];
    const float os = ((const float*)C.out_scale.data())[0];
    for (int i = 0; i < N_EMBD; ++i) cur[i] *= os;
    if (g_dbg) fprintf(stderr, "  [cpu] acc                   : %.6g %.6g %.6g %.6g\n  [cpu] inp(final)            : %.6g %.6g %.6g %.6g\n",
                       acc[0], acc[1], acc[2], acc[3], cur[0], cur[1], cur[2], cur[3]);
    memcpy(inp, cur.data(), sizeof(float) * N_EMBD);
}

// ---------------- M1/M2: eine Schicht GPU vs CPU ----------------
static void run_layer_parity(int l, const char* label) {
    const int cap = 4;
    const int hd = hd_of(l);
    fprintf(stderr, "\n=== %s: Schicht %d (%s, attn_q Typ %d) ===\n", label, l,
            IS_SWA[l] ? "SWA" : "FULL", tinfo("blk." + std::to_string(l) + ".attn_q.weight").type);
    CpuLayer C = load_cpu_layer(l, cap);
    std::vector<float> inp_cpu(N_EMBD), attn_cpu((size_t)N_HEAD * hd);
    int top_cpu[8], top_gpu[8]; float wts_cpu[8], wts_gpu[8];

    for (int pos = 0; pos < cap; ++pos) {
        // deterministischer seeded Eingabevektor (identisch fuer GPU und CPU)
        std::vector<float> seed(N_EMBD);
        for (int i = 0; i < N_EMBD; ++i)
            seed[i] = 0.6f * sinf(0.11f * i + 1.3f) + 0.3f * cosf(0.071f * i) + 0.05f * sinf(0.9f * i);
        upload(seed.data(), D.inp, N_EMBD);
        memcpy(inp_cpu.data(), seed.data(), sizeof(float) * N_EMBD);

        forward_layer_gpu(l, pos, cap, top_gpu, wts_gpu);
        forward_layer_cpu(l, pos, cap, C, inp_cpu.data(), top_cpu, wts_cpu, attn_cpu);

        std::vector<float> attn_gpu((size_t)N_HEAD * hd), out_gpu(N_EMBD);
        download(D.attn, attn_gpu.data(), N_HEAD * hd);
        download(D.inp, out_gpu.data(), N_EMBD);

        Stats s_attn = cmp(attn_gpu.data(), attn_cpu.data(), N_HEAD * hd);
        Stats s_out = cmp(out_gpu.data(), inp_cpu.data(), N_EMBD);
        bool top_same = memcmp(top_cpu, top_gpu, sizeof(top_cpu)) == 0;
        double wmax = 0;
        for (int i = 0; i < 8; ++i) wmax = std::max(wmax, fabs((double)wts_cpu[i] - (double)wts_gpu[i]));
        printf("%s pos%d: attn_out cos=%.10f maxAbs=%.3e | Schichtausgang cos=%.10f maxAbs=%.3e bitwise=%d/%d | Top8 %s (maxWeightDiff=%.3e) cpu[%s] gpu[%s]\n",
               label, pos, s_attn.cos, s_attn.max_abs, s_out.cos, s_out.max_abs, s_out.bitwise, N_EMBD,
               top_same ? "IDENTISCH" : "ABWEICHEND", wmax,
               fmt_ids(top_cpu).c_str(), fmt_ids(top_gpu).c_str());
        fflush(stdout);
    }
}

// ---------------- M3: alle 30 Schichten + lm_head vs Logitdump ----------------
static FILE* g_dump = nullptr;
static void run_m3() {
    const int cap = 7;
    fprintf(stderr, "\n=== M3: 30 Schichten im Strom, lm_head + Softcap vs p3_q_hallo.bin ===\n");
    ck(cudaMemset(D.kvK, 0, (size_t)30 * 8 * cap * HD_FULL * 4), "memset kvK");
    ck(cudaMemset(D.kvV, 0, (size_t)30 * 8 * cap * HD_FULL * 4), "memset kvV");

    FILE* out = fopen((std::string(DIR) + "/m3_logits.bin").c_str(), "wb");
    const float emb_scale = sqrtf((float)N_EMBD);
    const long long tok_rb = Q::row_bytes(8, N_EMBD);

    for (int pos = 0; pos < cap; ++pos) {
        // Einbettung: token_embd-Zeile dequantisieren, mal sqrt(n_embd)
        std::vector<float> row(N_EMBD);
        if (!Q::dequant_row(Q::Type::Q8_0, read_bytes(tinfo("token_embd.weight").off + (long long)SEQ_HALLO[pos] * tok_rb, tok_rb).data(), row.data(), N_EMBD)) {
            fprintf(stderr, "token_embd dequant fehlgeschlagen\n"); exit(1);
        }
        for (int i = 0; i < N_EMBD; ++i) row[i] *= emb_scale;
        upload(row.data(), D.inp, N_EMBD);

        for (int l = 0; l < N_LAYERS; ++l) {
            int ids[8]; float wts[8];
            forward_layer_gpu(l, pos, cap, ids, wts);
            fprintf(stderr, "router pos%d l%02d top8:", pos, l);
            for (int i = 0; i < 8; ++i) fprintf(stderr, " %d(%.5f)", ids[i], wts[i]);
            fprintf(stderr, "\n");
        }

        // output_norm + gebundener lm_head (token_embd) in 8192er-Brocken + Softcap
        auto onorm = read_tensor("output_norm.weight");
        upload_b(onorm.data(), D.normw, N_EMBD * 4);
        rms_norm_gpu(D.inp, D.normw, D.cur, N_EMBD);
        quant_rows(D.cur, D.xq, N_EMBD);
        const float inv_cap = (float)(1.0 / SOFTCAP);
        for (long long v0 = 0; v0 < N_VOCAB; v0 += 8192) {
            const int rows = (int)std::min<long long>(8192, N_VOCAB - v0);
            auto w = read_bytes(tinfo("token_embd.weight").off + v0 * tok_rb, tok_rb * rows);
            void* dw = xalloc(w.size()); upload_b(w.data(), dw, w.size());
            K::iq_mmvq(8, dw, D.xq, D.chunk, N_EMBD, rows, 1, nullptr);
            cudaFree(dw);
            softcap_k<<<(rows + 255) / 256, 256>>>(D.chunk, D.chunk, rows, inv_cap, (float)SOFTCAP);
            ck(cudaMemcpy(D.logits + v0, D.chunk, (size_t)rows * 4, cudaMemcpyDeviceToDevice), "logit chunk");
        }
        std::vector<float> lg(N_VOCAB);
        download(D.logits, lg.data(), N_VOCAB);
        // Dump-Record lesen und vergleichen
        long long dpos = 0, dn = 0;
        if (fread(&dpos, 8, 1, g_dump) != 1 || fread(&dn, 8, 1, g_dump) != 1 || dn != N_VOCAB) {
            fprintf(stderr, "M3: Dump-Record pos%d defekt\n", pos); exit(1);
        }
        std::vector<float> ref((size_t)N_VOCAB);
        if (fread(ref.data(), 4, (size_t)N_VOCAB, g_dump) != (size_t)N_VOCAB) { fprintf(stderr, "M3: Dump-Read\n"); exit(1); }
        Stats s = cmp(lg.data(), ref.data(), N_VOCAB);
        // cos_lp: Log-Softmax beider Vektoren (double)
        double lse_a = -INFINITY, lse_b = -INFINITY;
        for (int i = 0; i < N_VOCAB; ++i) { lse_a = std::max(lse_a, (double)lg[i]); lse_b = std::max(lse_b, (double)ref[i]); }
        double sa = 0, sb = 0, da2 = 0, db2 = 0, dd = 0;
        for (int i = 0; i < N_VOCAB; ++i) {
            double pa = (double)lg[i] - lse_a, pb = (double)ref[i] - lse_b;
            sa += exp(pa); sb += exp(pb);
        }
        for (int i = 0; i < N_VOCAB; ++i) {
            double pa = log(exp((double)lg[i] - lse_a) / sa), pb = log(exp((double)ref[i] - lse_b) / sb);
            da2 += pa * pa; db2 += pb * pb; dd += pa * pb;
        }
        double cos_lp = dd / (sqrt(da2) * sqrt(db2));
        int am_a = 0, am_b = 0;
        for (int i = 1; i < N_VOCAB; ++i) { if (lg[i] > lg[am_a]) am_a = i; if (ref[i] > ref[am_b]) am_b = i; }
        printf("M3 pos%d: argmax gpu=%d cpu=%d %s | cos_raw=%.10f cos_lp=%.10f maxAbs=%.3e\n",
               pos, am_a, am_b, am_a == am_b ? "MATCH" : "ABWEICHEND", s.cos, cos_lp, s.max_abs);
        fflush(stdout);
        if (out) {
            long long p = pos, n = N_VOCAB;
            fwrite(&p, 8, 1, out); fwrite(&n, 8, 1, out); fwrite(lg.data(), 4, (size_t)N_VOCAB, out);
        }
    }
    if (out) fclose(out);
}

int main(int argc, char** argv) {
    load_manifest();
    gfile = fopen(GGUF, "rb");
    if (!gfile) { fprintf(stderr, "GGUF nicht oeffnbar\n"); return 1; }
    { auto b = read_tensor("rope_freqs.weight"); g_ropeff.assign(N_EMBD, 0.f); memcpy(g_ropeff.data(), b.data(), b.size()); }

    const std::string mode = argc > 1 ? argv[1] : "all";
    g_dbg = getenv("LPAR_DEBUG") ? 1 : 0;
    dev_init(7);
    upload(g_ropeff.data(), D.ropeff, HD_FULL);
    vram("nach dev_init");

    if (mode == "m1" || mode == "all") { run_layer_parity(0, "M1-SWA-Q6K"); vram("nach M1"); }
    if (mode == "m1b" || mode == "all") { run_layer_parity(3, "M1-SWA-Q2K"); vram("nach M1b"); }
    if (mode == "m2" || mode == "all") { run_layer_parity(5, "M2-FULL"); vram("nach M2"); }
    if (mode == "m3" || mode == "all") {
        g_dump = fopen(DUMP, "rb");
        if (!g_dump) { fprintf(stderr, "Logitdump %s nicht gefunden\n", DUMP); return 1; }
        run_m3();
        fclose(g_dump);
        vram("nach M3");
    }

    ck(cudaDeviceSynchronize(), "sync");
    vram("vor Free");
    cudaFree(D.inp); cudaFree(D.cur); cudaFree(D.tmp); cudaFree(D.acc); cudaFree(D.act);
    cudaFree(D.router); cudaFree(D.scores); cudaFree(D.q); cudaFree(D.kraw); cudaFree(D.vraw);
    cudaFree(D.attn); cudaFree(D.kvK); cudaFree(D.kvV); cudaFree(D.a2112); cudaFree(D.b2112);
    cudaFree(D.act2112); cudaFree(D.guout); cudaFree(D.eact); cudaFree(D.edown); cudaFree(D.normw);
    cudaFree(D.scalew); cudaFree(D.ropeff); cudaFree(D.gatew); cudaFree(D.xq); cudaFree(D.actq);
    cudaFree(D.eactq); cudaFree(D.attnq); cudaFree(D.act2112q); cudaFree(D.logits); cudaFree(D.chunk);
    vram("nach Free");
    fclose(gfile);
    return 0;
}
