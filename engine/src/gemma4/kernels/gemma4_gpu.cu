// gemma4_gpu.cu - Welle 4c: die GPU-Decode-Kernel des Gemma-4-Engine-Pfads (Ziel strata_gemma4).
//
// Arithmetik und Kernel-Form sind dem bewaehrten Paritaets-Harness gemma4_lpar.cu (Welle 4b)
// entnommen - attn_out cos >= 0.99998, Schichtausgang cos >= 0.99992, Top-8 identisch.  Anders als
// der Harness laedt diese Seite die dichte Projektionen und token_embd EINMAL auf das Geraet; pro
// Schicht werden nur die 8 vom Router gewaehlten Expertenscheiben aus der Host-Arena hochgeladen
// (gate_up Q2_K + down Q4_0, in persistenten Buffern, nach Gebrauch wiederverwendet statt cudaFree).
//
// Fallstricke aus 4a/4b, hier eingebaut:
// - quantize_q8_1_rows verlangt GERATEzeiger (die Aktivierungen sind hier immer Geraetpuffer);
// - KV-Puffer PRO Schicht (Offset l * 8 * cap * head_dim_full);
// - output_norm-Gewicht vor dem rms_norm hochladen (head_logits laedt es erst in normw);
// - rope_k Blockindex blockIdx.x * n_rot;
// - down-Zeilenlaenge 704 nur als Q4_0 (256er-Formate schneiden auf 512 ab).
#include "gemma4_gpu.hpp"

#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>

namespace K = strata::kernels;
namespace Q = strata::quant;

namespace strata::gemma4::gpu {
namespace {

// Welle 7b: KV_HEADS_MAX(8) as a uniform per-layer stride is GONE.  The GGUF's per-layer
// attention.head_count_kv (8 on the 25 SWA layers, 2 on the 5 full layers) and the two head widths
// (256 / 512) now cut kvK/kvV per layer - see kv_layout() in gemma4_gpu.hpp.
// Stufe 1c: 512 -> 4096.  The row table holds only the np scores and their softmax weights (two floats
// per position, NOT the K/V vectors), so 4096 costs 32 KiB static shared memory - inside the 48 KiB a
// sm_86 block may take without cudaFuncSetAttribute.  This is what lets --serve run a real conversation:
// the five full-attention layers grow with the context, the 25 sliding-window layers stay at 1024.
constexpr int CAPMAX = 4096;      // shared-memory room for one attention row (np <= cap <= CAPMAX)

void ck(cudaError_t e, const char* what, std::string& err) {
    if (e != cudaSuccess) {
        err = std::string("cuda ") + what + ": " + cudaGetErrorString(e);
        return;
    }
}
#define LCK_OR_FAIL() do { cudaError_t e_ = cudaGetLastError(); if (e_ != cudaSuccess) { \
    err = std::string("kernel launch @") + __FILE__ + ":" + std::to_string(__LINE__) + ": " + cudaGetErrorString(e_); return false; } } while (0)

// ---------------- device helpers (wortlich aus gemma4_lpar.cu) ----------------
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

// ---------------- kernels (wortlich aus gemma4_lpar.cu, attn mit CAPMAX 64) ----------------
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
__global__ void attn_decode_k(const float* __restrict__ q, const float* __restrict__ kk,
                              const float* __restrict__ kv, float* __restrict__ out,
                              int n_head, int n_head_kv, int hd, int cap, int lo, int pos, int circular) {
    __shared__ float sm[CAPMAX * 2];
    const int h = blockIdx.x;
    const int hkv = h / (n_head / n_head_kv);
    const float* qh = q + h * hd;
    const int np = pos - lo + 1;
    // Welle 7b: cap is now the LAYER's own cell count (min(window, cap) on SWA layers, cap on full
    // layers).  A circular (SWA) layer holds exactly the last cap positions, so absolute position p
    // lives in cell p % cap - identical reads to the old full-context layout as long as the window
    // is what the layer ever reads (lo = pos - window + 1).
    // Stufe 1c: walk the row in blockDim-strides.  The old form was "if (threadIdx.x < np)" against a
    // 256-thread launch, so every position from 256 on never got a score and the softmax read untouched
    // shared memory - the cap was really 256, not 512.  Each position still gets its own dot product in
    // the same order, so rows up to 256 positions are bit-identical to before.
    for (int p = threadIdx.x; p < np; p += blockDim.x) {
        const int cell = circular ? (lo + p) % cap : lo + p;
        const float* kp = kk + ((hkv * cap + cell) * hd);
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int i = 0;
        for (; i + 4 <= hd; i += 4) {
            s0 += qh[i] * kp[i]; s1 += qh[i + 1] * kp[i + 1];
            s2 += qh[i + 2] * kp[i + 2]; s3 += qh[i + 3] * kp[i + 3];
        }
        for (; i < hd; ++i) s0 += qh[i] * kp[i];
        sm[p] = (s0 + s1) + (s2 + s3);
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
        for (int p = 0; p < np; ++p) {
            const int cell = circular ? (lo + p) % cap : lo + p;
            acc += sm[np + p] * kv[((hkv * cap + cell) * hd) + d];
        }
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
// acc[i] += w * es * d[i]  (es = Skalar ffn_down_exps.scale[e], w = renormiertes Router-Gewicht)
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

// ---------------- host helpers ----------------
void* xalloc(size_t n, std::string& err) {
    void* p = nullptr;
    if (cudaMalloc(&p, n) != cudaSuccess) { err = "cudaMalloc failed"; return nullptr; }
    return p;
}
bool upload_b(const void* host, void* dev, size_t bytes) {
    return cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

// dichte Projektion: Q6_K (14) laeuft ueber native_mmvq (fehlt in STRATA_MMVQ_FMTS, verlangt
// expliziten nicht-null Stream), alles andere ueber iq_mmvq - genau wie im Harness.
void gpu_matvec(State& S, int type, const void* w, const void* xq, float* y, int n_in, int n_out) {
    if (type == 14) K::native_mmvq(14, w, xq, y, n_in, n_out, 1, S.stream);
    else K::iq_mmvq(type, w, xq, y, n_in, n_out, 1, nullptr);
}
void quant_rows(State& S, const float* x, void* q, int cols) { K::quantize_q8_1_rows(x, 1, cols, q, S.stream); }

// M0: Event an einer Abschnittsgrenze (nur mit GEMMA4_PROF=1)
#define PBOUND(i) if (g_prof) cudaEventRecord(ev[(i)], (cudaStream_t) 0)

// softmax + ggml_argsort_top_k + Renormalisierung (Clamp 6.103515625e-5), wortlich wie fwd.hpp/Harness
void softmax_host(const float* x, float* y, int n) {
    float mx = -INFINITY;
    for (int i = 0; i < n; ++i) if (x[i] > mx) mx = x[i];
    double sum = 0.0;
    for (int i = 0; i < n; ++i) { y[i] = expf(x[i] - mx); sum += y[i]; }
    const float inv = (float)(1.0 / sum);
    for (int i = 0; i < n; ++i) y[i] *= inv;
}
void topk_renorm_host(const float* probs, int n_expert, int n_used, int* idx, float* wts) {
    std::vector<int> v((size_t) n_expert);
    for (int i = 0; i < n_expert; ++i) v[(size_t) i] = i;
    std::partial_sort(v.begin(), v.begin() + n_used, v.end(),
                      [&](int a, int b) { return probs[a] > probs[b]; });
    float wsum = 0.0f;
    for (int i = 0; i < n_used; ++i) { idx[i] = v[(size_t) i]; wts[i] = probs[v[(size_t) i]]; wsum += wts[i]; }
    if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
    for (int i = 0; i < n_used; ++i) wts[i] /= wsum;
}

// ---------------- Welle 4d M0: Abschnittsprofil (GEMMA4_PROF=1) ----------------
// CUDA-Events an den Grenzen einer Schicht: ein Sync pro Schicht, die Intervalle zwischen den
// Events sind die GPU-Zeit der Abschnitte.  Reine Host-Arbeit (softmax/top-k, Vokabel-Scan) laeuft
// ueber die Chrono-Konten prof_host().  Ohne GEMMA4_PROF=1 passiert nichts davon.
const int NSEC = 9;
const char* SEC_NAME[NSEC] = {"norm+quant", "q_proj+rope", "k/v_proj+store", "attention+out",
                              "dense_ffn", "router_gpu+D2H", "host_softmax+top8", "experten (8)",
                              "tail_norms+residual"};
double sec_ms[NSEC];
long sec_n;
cudaEvent_t ev[NSEC + 1];
bool ev_live = false;
const bool g_prof = [] { const char* e = std::getenv("GEMMA4_PROF"); return e && e[0] == '1'; }();
std::map<std::string, double> host_ms;
std::map<std::string, long> host_cnt;
// Upload-Zeit der Experten-Scheiben (cudaMemcpy ist synchron, die Host-Wall ist die Kopierzeit)
double copy_ms;
long copy_bytes;
// LRU-Zeitstempel-Zaehler des Experten-Caches (monoton, je Verwendung eins weiter)
uint64_t g_stamp = 0;
// Fehlersuche: GEMMA4_DBG=1 druckt die Cache-Schritte auf stderr
const bool g_dbg = [] { const char* e = std::getenv("GEMMA4_DBG"); return e && e[0] == '1'; }();
}  // namespace

bool prof_on() { return g_prof; }
void prof_host(const char* name, double ms) {
    if (!g_prof) return;
    host_ms[name] += ms;
    ++host_cnt[name];
}
void prof_report() {
    if (!g_prof) return;
    std::printf("\n== M0-Profil (GEMMA4_PROF=1; Events je Schicht, ein Sync pro Schicht) ==\n");
    double tot = 0.0;
    for (int i = 0; i < NSEC; ++i) {
        std::printf("  %-24s %8.1f ms  (%6ld Schichten, %6.3f ms/Schicht)\n", SEC_NAME[i], sec_ms[i], sec_n,
                    sec_n ? sec_ms[i] / (double) sec_n : 0.0);
        tot += sec_ms[i];
    }
    std::printf("  %-24s %8.1f ms  -> davon PCIe-Upload %8.1f ms (%.2f GiB/s bei %.0f MiB)\n", "Summe Schichten",
                tot, copy_ms, copy_ms > 0 ? (double) copy_bytes / 1073741824.0 / (copy_ms / 1e3) : 0.0,
                (double) copy_bytes / 1048576.0);
    for (auto& kv : host_ms)
        std::printf("  %-24s %8.1f ms  (%ld Aufrufe)\n", kv.first.c_str(), kv.second, host_cnt[kv.first]);
    std::fflush(stdout);
}

// ---------------- create / destroy ----------------
State* create(const strata::core::Gemma4Geometry& gg, int cap, std::string& err) {
    if (cap < 1 || cap > CAPMAX) { err = "gpu cap must be 1.." + std::to_string(CAPMAX); return nullptr; }
    State* Sp = new State();
    State& S = *Sp;
    S.g = gg;
    S.cap = cap;
    const int NE = (int) gg.n_embd, NL = (int) gg.n_layers;
    const int HD = (int) gg.head_dim_full, NH = (int) gg.n_head;
    const int NFF_E = (int) gg.n_ff_expert, NFF_S = (int) gg.n_ff_shared, NX = (int) gg.n_expert;
    // Welle 7b: the KV is cut per layer from the GGUF's own fields (head_count_kv 8/2, head_dim 256/512,
    // SWA layers only their window).  kv_floats = what ONE of kvK/kvV needs; the old form was
    // NL * 8 * cap * 512 for every layer regardless of what it reads.
    std::vector<KvLayer> layout;
    const int64_t kv_floats = kv_layout(gg, cap, layout);
    int nkv_max = 0;   // the scratch kraw/vraw must fit the widest layer (nkv * head_dim)
    for (const KvLayer& k : layout) nkv_max = std::max(nkv_max, k.nkv);
    auto mal = [&](float** p, size_t floats) {
        *p = (float*) xalloc(floats * 4, err);
        return *p != nullptr;
    };
    if (!mal(&S.inp, NE) || !mal(&S.cur, NE) || !mal(&S.tmp, NE) || !mal(&S.acc, NE) || !mal(&S.act, NE) ||
        !mal(&S.router, NE) || !mal(&S.scores, NX) ||
        !mal(&S.q, (size_t)NH * HD) || !mal(&S.kraw, (size_t)nkv_max * HD) || !mal(&S.vraw, (size_t)nkv_max * HD) ||
        !mal(&S.attn, (size_t)NH * HD) ||
        !mal(&S.kvK, (size_t)kv_floats) || !mal(&S.kvV, (size_t)kv_floats) ||
        !mal(&S.a2112, NFF_S) || !mal(&S.b2112, NFF_S) || !mal(&S.act2112, NFF_S) ||
        !mal(&S.guout, 2 * NFF_E) || !mal(&S.eact, NFF_E) || !mal(&S.edown, NE) ||
        !mal(&S.normw, NE) || !mal(&S.scalew, NE) || !mal(&S.ropeff, HD) || !mal(&S.gatew, (size_t)NX * NE) ||
        !mal(&S.logits, (size_t)gg.n_vocab) || !mal(&S.chunk, 8192)) {
        destroy(Sp); return nullptr;
    }
    auto malb = [&](uint8_t** p, size_t bytes) {
        *p = (uint8_t*) xalloc(bytes, err);
        return *p != nullptr;
    };
    if (!malb(&S.xq, (NE / 32) * 36) || !malb(&S.actq, (NE / 32) * 36) || !malb(&S.eactq, (NFF_E / 32) * 36) ||
        !malb(&S.attnq, ((size_t)NH * HD / 32) * 36) || !malb(&S.act2112q, (NFF_S / 32) * 36)) {
        destroy(Sp); return nullptr;
    }
    // persistent expert slices: gate_up (Q2_K, 2*n_ff_expert rows) + down (Q4_0, n_embd rows)
    const size_t gu_bytes = Q::row_bytes(10, NE) * (size_t)(2 * NFF_E);
    const size_t dn_bytes = Q::row_bytes(2, NFF_E) * (size_t)NE;
    if (!malb(&S.dgu, gu_bytes) || !malb(&S.ddn, dn_bytes)) { destroy(Sp); return nullptr; }
    S.kv = std::move(layout);
    if (cudaMemset(S.kvK, 0, (size_t)kv_floats * 4) != cudaSuccess ||
        cudaMemset(S.kvV, 0, (size_t)kv_floats * 4) != cudaSuccess) {
        err = "cudaMemset kv failed"; destroy(Sp); return nullptr;
    }
    if (cudaStreamCreate((cudaStream_t*)&S.stream) != cudaSuccess) { err = "cudaStreamCreate failed"; destroy(Sp); return nullptr; }
    if (g_prof) {
        for (int i = 0; i <= NSEC; ++i)
            if (cudaEventCreate(&ev[i]) != cudaSuccess) { err = "prof events failed"; destroy(Sp); return nullptr; }
        ev_live = true;
    }
    S.dense.assign((size_t)NL, DenseDev{});
    return Sp;
}

void destroy(State* S) {
    if (!S) return;
    if (S->stream) cudaStreamDestroy((cudaStream_t) S->stream);
    for (DenseDev& d : S->dense) {
        cudaFree(d.attn_q); cudaFree(d.attn_k); cudaFree(d.attn_v); cudaFree(d.attn_output);
        cudaFree(d.ffn_gate); cudaFree(d.ffn_up); cudaFree(d.ffn_down);
        cudaFree(d.attn_norm); cudaFree(d.attn_q_norm); cudaFree(d.attn_k_norm); cudaFree(d.ffn_norm);
        cudaFree(d.post_attention_norm); cudaFree(d.post_ffw_norm); cudaFree(d.post_ffw_norm_1);
        cudaFree(d.post_ffw_norm_2); cudaFree(d.pre_ffw_norm_2); cudaFree(d.out_scale);
        cudaFree(d.gate_inp); cudaFree(d.gate_inp_scale); cudaFree(d.dn_scale);
    }
    cudaFree(S->token_embd);
    cudaFree(S->inp); cudaFree(S->cur); cudaFree(S->tmp); cudaFree(S->acc); cudaFree(S->act);
    cudaFree(S->router); cudaFree(S->scores); cudaFree(S->q); cudaFree(S->kraw); cudaFree(S->vraw);
    cudaFree(S->attn); cudaFree(S->kvK); cudaFree(S->kvV); cudaFree(S->a2112); cudaFree(S->b2112);
    cudaFree(S->act2112); cudaFree(S->guout); cudaFree(S->eact); cudaFree(S->edown); cudaFree(S->normw);
    cudaFree(S->scalew); cudaFree(S->ropeff); cudaFree(S->gatew); cudaFree(S->xq); cudaFree(S->actq);
    cudaFree(S->eactq); cudaFree(S->attnq); cudaFree(S->act2112q); cudaFree(S->logits); cudaFree(S->chunk);
    cudaFree(S->dgu); cudaFree(S->ddn);
    cudaFree(S->cache);
    if (S->copy_stream) cudaStreamDestroy((cudaStream_t) S->copy_stream);
    for (int i = 0; i < 8; ++i) if (S->ev_copy[i]) cudaEventDestroy((cudaEvent_t) S->ev_copy[i]);
    delete S;
}

// ---------------- uploads ----------------
bool load_rope_freqs(State* S, const float* host, int n, std::string& err) {
    if (n > (int) S->g.head_dim_full) n = (int) S->g.head_dim_full;
    if (!upload_b(host, S->ropeff, (size_t)n * 4)) { err = "rope_freqs upload failed"; return false; }
    return true;
}
bool load_token_embd(State* S, const uint8_t* host, size_t bytes, std::string& err) {
    S->token_embd = (uint8_t*) xalloc(bytes, err);
    if (!S->token_embd) return false;
    if (!upload_b(host, S->token_embd, bytes)) { err = "token_embd upload failed"; return false; }
    return true;
}

bool load_layer_dense(State* S, int l, const DenseHost& th, std::string& err) {
    const strata::core::Gemma4Geometry& g = S->g;
    const int NE = (int) g.n_embd, NH = (int) g.n_head, NX = (int) g.n_expert;
    const int hd = (int) g.head_dim(l), nkv = (int) g.n_head_kv(l);
    const int NFF_E = (int) g.n_ff_expert, NFF_S = (int) g.n_ff_shared;
    DenseDev& d = S->dense[(size_t)l];
    d.attn_q_type = th.attn_q_type;
    d.attn_output_type = th.attn_output_type;
    auto up_q = [&](void** dst, const uint8_t* src, int type, int n_in, int rows) {
        const size_t bytes = Q::row_bytes(type, n_in) * (size_t)rows;
        *dst = xalloc(bytes, err);
        return *dst && upload_b(src, *dst, bytes);
    };
    auto up_f = [&](float** dst, const uint8_t* src, int floats) {
        *dst = (float*) xalloc((size_t)floats * 4, err);
        return *dst && upload_b(src, *dst, (size_t)floats * 4);
    };
    if (!up_q(&d.attn_q, th.attn_q, th.attn_q_type, NE, NH * hd)) return false;
    if (!up_q(&d.attn_k, th.attn_k, 8, NE, nkv * hd)) return false;
    if (th.attn_v && !up_q(&d.attn_v, th.attn_v, 8, NE, nkv * hd)) return false;
    if (!up_q(&d.attn_output, th.attn_output, th.attn_output_type, NH * hd, NE)) return false;
    if (!up_q(&d.ffn_gate, th.ffn_gate, 10, NE, NFF_S)) return false;
    if (!up_q(&d.ffn_up, th.ffn_up, 10, NE, NFF_S)) return false;
    if (!up_q(&d.ffn_down, th.ffn_down, 2, NFF_S, NE)) return false;
    if (!up_f(&d.attn_norm, th.attn_norm, NE)) return false;
    if (!up_f(&d.attn_q_norm, th.attn_q_norm, hd)) return false;
    if (!up_f(&d.attn_k_norm, th.attn_k_norm, hd)) return false;
    if (!up_f(&d.ffn_norm, th.ffn_norm, NE)) return false;
    if (!up_f(&d.post_attention_norm, th.post_attention_norm, NE)) return false;
    if (!up_f(&d.post_ffw_norm, th.post_ffw_norm, NE)) return false;
    if (!up_f(&d.post_ffw_norm_1, th.post_ffw_norm_1, NE)) return false;
    if (!up_f(&d.post_ffw_norm_2, th.post_ffw_norm_2, NE)) return false;
    if (!up_f(&d.pre_ffw_norm_2, th.pre_ffw_norm_2, NE)) return false;
    if (!up_f(&d.out_scale, th.out_scale, 1)) return false;
    if (!up_f(&d.gate_inp, th.gate_inp, NX * NE)) return false;
    if (!up_f(&d.gate_inp_scale, th.gate_inp_scale, NE)) return false;
    if (!up_f(&d.dn_scale, th.dn_scale, NX)) return false;
    return true;
}

bool set_embedding(State* S, const float* row_host, std::string& err) {
    if (!upload_b(row_host, S->inp, (size_t)S->g.n_embd * 4)) { err = "embedding upload failed"; return false; }
    return true;
}

// ---------------- Welle 4d M2: pinnte Arena + Experten-Cache in VRAM ----------------
bool pin_host_arena(const void* host, size_t bytes, std::string& err) {
    static const bool on = [] { const char* e = std::getenv("GEMMA4_PIN"); return !e || e[0] != '0'; }();
    if (!on || host == nullptr || bytes == 0) return false;
    const cudaError_t e = cudaHostRegister((void*) host, bytes, cudaHostRegisterReadOnly | cudaHostRegisterPortable);
    if (e != cudaSuccess) { err = std::string("cudaHostRegister: ") + cudaGetErrorString(e); return false; }
    return true;
}

bool enable_expert_cache(State* S, const ExpertHost* ex, int64_t n_layers, int want, std::string& err) {
    static const int wenv = [] {
        const char* e = std::getenv("GEMMA4_EXPERT_CACHE");
        if (!e || e[0] == '\0') return 128;              // Standard: alle Experten einer Schicht in VRAM
        return atoi(e);
    }();
    if (want < 0) want = wenv;
    const int NE = (int) S->g.n_embd, NFF_E = (int) S->g.n_ff_expert;
    const size_t gu_b = Q::row_bytes(10, NE) * (size_t) (2 * NFF_E);
    const size_t dn_b = Q::row_bytes(2, NFF_E) * (size_t) NE;
    S->blob_bytes = gu_b + dn_b;
    // ein Blob muss zusammenhaengend sein (Arena-Layout [gate_up|down]), sonst hilft der Cache nicht
    if (ex[0].gu_stride != S->blob_bytes || ex[0].dn_stride != S->blob_bytes) {
        err = "expert arena is not contiguous per expert (gu_stride != blob)";
        return false;
    }
    if (want <= 0) return true;                          // GEMMA4_EXPERT_CACHE=0: 4c-Pfad, kein Cache
    if (g_dbg) std::fprintf(stderr, "[cache] want=%d blob=%zu gu=%zu dn=%zu stride=%zu/%zu\n",
                            want, S->blob_bytes, gu_b, dn_b, ex[0].gu_stride, ex[0].dn_stride), std::fflush(stderr);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { err = "cudaMemGetInfo failed"; return false; }
    const size_t reserve = 384ull << 20;                // Atemraum fuer den Rest des Laufs
    int k = want;
    while (k > 0) {
        const size_t need = (size_t) n_layers * (size_t) k * S->blob_bytes;
        if (need > free_b - (free_b > reserve ? reserve : 0)) { --k; continue; }
        void* c = nullptr;
        if (cudaMalloc(&c, need) != cudaSuccess) { cudaGetLastError(); --k; continue; }
        S->cache = (uint8_t*) c;
        if (g_dbg) std::fprintf(stderr, "[cache] k=%d need=%zu frei=%.2f GiB\n", k, need, free_b / 1073741824.0), std::fflush(stderr);
        S->cache_id.assign((size_t) n_layers * k, -1);      // Host-Seite: die Slot-Wahl passiert auf dem CPU
        S->cache_stamp.assign((size_t) n_layers * k, 0ull);
        break;
    }
    if (k <= 0) return true;                                  // kein Fehler: ohne Cache laeuft es wie in 4c
    if (cudaStreamCreateWithFlags((cudaStream_t*)&S->copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaFree(S->cache);
        S->cache = nullptr; S->cache_k = 0; cudaGetLastError();
        return true;
    }
    for (int i = 0; i < 8; ++i) {
        cudaEvent_t ee = nullptr;
        if (cudaEventCreateWithFlags(&ee, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(S->cache);
            S->cache = nullptr; S->cache_k = 0; S->copy_stream = nullptr;
            return true;
        }
        S->ev_copy[i] = (void*) ee;
    }
    S->cache_k = k;
    if (g_dbg) std::fprintf(stderr, "[cache] bereit: k=%d\n", k), std::fflush(stderr);
    std::printf("  expert cache : %d Slots je Schicht (%zu B Blob, %.2f GiB VRAM; frei war %.2f GiB von %.2f GiB)\n",
                k, S->blob_bytes, (double) n_layers * k * S->blob_bytes / (1024.0 * 1024 * 1024),
                free_b / (1024.0 * 1024 * 1024), total_b / (1024.0 * 1024 * 1024));
    return true;
}

// ---------------- one layer, one position (Ablauf identisch zu gemma4_lpar.cu forward_layer_gpu) ----------------
bool forward_layer(State* S, int l, int pos, const ExpertHost& ex, int* top_ids, float* top_wts, std::string& err) {
    const strata::core::Gemma4Geometry& g = S->g;
    const bool swa = g.is_swa_layer(l);
    const int NE = (int) g.n_embd, NH = (int) g.n_head, NX = (int) g.n_expert, NU = (int) g.n_expert_used;
    const int hd = (int) g.head_dim(l), nkv = (int) g.n_head_kv(l);
    const int NFF_E = (int) g.n_ff_expert, NFF_S = (int) g.n_ff_shared;
    const double base = g.rope_base(l);
    const float theta_scale = (float)pow(base, -2.0 / (double)hd);
    const int cap = S->cap;
    const KvLayer& kl = S->kv[(size_t) l];   // Welle 7b: this layer's own cells/stride (SWA = window, circular)
    DenseDev& d = S->dense[(size_t)l];
    if (!d.attn_q) { err = "layer " + std::to_string(l) + ": dense side not loaded"; return false; }
    // Full layers need a real cell; SWA layers are circular, their room is the run's cap.
    if (!kl.circular && pos >= kl.cap_l) { err = "position " + std::to_string(pos) + " exceeds the KV room"; return false; }
    if (pos >= cap) { err = "position " + std::to_string(pos) + " exceeds the KV room"; return false; }
    // KV-Cache pro Schicht (Fallstrick 4b: ein gemeinsamer Puffer ueberschreibt Schicht 0).
    // Welle 7b: Schicht-Offset und -Stride kommen aus der GGUF-Geometrie (kv_layout), nicht mehr
    // aus 8 x cap x head_dim_full.
    float* kvk = S->kvK + kl.offset;
    float* kvv = S->kvV + kl.offset;
    PBOUND(0);

    // attn_norm -> cur, q8_1-Aktivierung
    rms_norm_k<<<1, 256>>>(S->inp, d.attn_norm, S->cur, NE, (float)g.rms_eps);
    quant_rows(*S, S->cur, S->xq, NE);
    LCK_OR_FAIL();
    PBOUND(1);

    // Q: matvec, q_norm je Kopf, RoPE
    gpu_matvec(*S, d.attn_q_type, d.attn_q, S->xq, S->q, NE, NH * hd);
    LCK_OR_FAIL();
    for (int h = 0; h < NH; ++h) rms_norm_k<<<1, 256>>>(S->q + h * hd, d.attn_q_norm, S->q + h * hd, hd, (float)g.rms_eps);
    rope_k<<<NH, 1>>>(S->q, hd, theta_scale, swa ? nullptr : S->ropeff, pos);
    LCK_OR_FAIL();
    PBOUND(2);

    // K und V (full layers: V = rohe K-Projektion)
    gpu_matvec(*S, 8, d.attn_k, S->xq, S->kraw, NE, nkv * hd);
    if (d.attn_v) {
        gpu_matvec(*S, 8, d.attn_v, S->xq, S->vraw, NE, nkv * hd);
    } else {
        if (cudaMemcpy(S->vraw, S->kraw, (size_t)nkv * hd * 4, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            err = "v=k copy failed"; return false;
        }
    }
    LCK_OR_FAIL();
    for (int h = 0; h < nkv; ++h) {
        rms_norm_k<<<1, 256>>>(S->kraw + h * hd, d.attn_k_norm, S->kraw + h * hd, hd, (float)g.rms_eps);
        rms_norm_k<<<1, 256>>>(S->vraw + h * hd, nullptr, S->vraw + h * hd, hd, (float)g.rms_eps);
        rope_k<<<1, 1>>>(S->kraw + h * hd, hd, theta_scale, swa ? nullptr : S->ropeff, pos);
        kv_store_k<<<(hd + 255) / 256, 256>>>(S->kraw + h * hd, S->vraw + h * hd,
                                              kvk + ((h * kl.cap_l + (kl.circular ? pos % kl.cap_l : pos)) * hd),
                                              kvv + ((h * kl.cap_l + (kl.circular ? pos % kl.cap_l : pos)) * hd), hd);
    }
    LCK_OR_FAIL();
    PBOUND(3);

    // Attention (SWA-Fenster / volles Feld), dann wo, post_attention_norm, Residual.
    // Welle 7b: der Kernel bekommt die EIGENE Zellenzahl der Schicht (kl.cap_l) und den
    // Circular-Flag, nicht mehr den globalen cap.
    const int lo = swa ? std::max(0, pos - (int)g.sliding_window + 1) : 0;
    attn_decode_k<<<NH, 256>>>(S->q, kvk, kvv, S->attn, NH, nkv, hd, kl.cap_l, lo, pos, kl.circular ? 1 : 0);
    LCK_OR_FAIL();
    quant_rows(*S, S->attn, S->attnq, NH * hd);
    gpu_matvec(*S, d.attn_output_type, d.attn_output, S->attnq, S->cur, NH * hd, NE);
    LCK_OR_FAIL();
    rms_norm_k<<<1, 256>>>(S->cur, d.post_attention_norm, S->tmp, NE, (float)g.rms_eps);
    add_k<<<(NE + 255) / 256, 256>>>(S->tmp, S->inp, S->tmp, NE);
    LCK_OR_FAIL();
    PBOUND(4);

    // dichte FFN-Schiene (shared expert)
    rms_norm_k<<<1, 256>>>(S->tmp, d.ffn_norm, S->cur, NE, (float)g.rms_eps);
    quant_rows(*S, S->cur, S->xq, NE);
    gpu_matvec(*S, 10, d.ffn_gate, S->xq, S->a2112, NE, NFF_S);
    gpu_matvec(*S, 10, d.ffn_up, S->xq, S->b2112, NE, NFF_S);
    LCK_OR_FAIL();
    gelu_mul_k<<<(NFF_S + 255) / 256, 256>>>(S->a2112, S->b2112, S->act2112, NFF_S);
    quant_rows(*S, S->act2112, S->act2112q, NFF_S);
    gpu_matvec(*S, 2, d.ffn_down, S->act2112q, S->cur, NFF_S, NE);
    LCK_OR_FAIL();
    rms_norm_k<<<1, 256>>>(S->cur, d.post_ffw_norm_1, S->cur, NE, (float)g.rms_eps);
    LCK_OR_FAIL();
    PBOUND(5);

    // MoE: Eingabe-Norm, Router (F32-GEMV), Softmax + Top-8-Renorm auf dem Host
    rms_norm_k<<<1, 256>>>(S->tmp, d.pre_ffw_norm_2, S->act, NE, (float)g.rms_eps);
    quant_rows(*S, S->act, S->actq, NE);
    rms_norm_k<<<1, 256>>>(S->tmp, nullptr, S->router, NE, (float)g.rms_eps);
    const float inv = 1.0f / sqrtf((float)NE);
    router_scale_k<<<(NE + 255) / 256, 256>>>(S->router, d.gate_inp_scale, S->router, NE, inv);
    gemv_f32_k<<<(NX + 3) / 4, dim3(32, 4)>>>(d.gate_inp, S->router, S->scores, NE, NX);
    LCK_OR_FAIL();
    PBOUND(6);
    std::vector<float> scores((size_t)NX), probs((size_t)NX);
    if (cudaMemcpy(scores.data(), S->scores, (size_t)NX * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "router download failed"; return false;
    }
    softmax_host(scores.data(), probs.data(), NX);
    topk_renorm_host(probs.data(), NX, NU, top_ids, top_wts);
    PBOUND(7);

    // Experten: die 8 ausgewaehlten Scheiben aus der Host-Arena, persistenten Buffer wiederverwenden
    if (cudaMemset(S->acc, 0, (size_t)NE * 4) != cudaSuccess) { err = "memset acc failed"; return false; }
    std::vector<float> dn_scale((size_t)NX);
    if (cudaMemcpy(dn_scale.data(), d.dn_scale, (size_t)NX * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "dn_scale download failed"; return false;
    }
    const size_t gu_bytes = Q::row_bytes(10, NE) * (size_t)(2 * NFF_E);
    const size_t dn_bytes = Q::row_bytes(2, NFF_E) * (size_t)NE;
    if (S->cache_k > 0) {
        // M2b: erst alle fehlenden Blobs asynchron auf den Nebenstream werfen, dann rechnen.  Der
        // Compute-Stream wartet je Experte nur auf DESSEN Event, waehrend der Nebenstream schon den
        // naechsten Blob schiebt - die Kopien laufen also parallel zum Rechnen des vorherigen.
        uint8_t* cbase = S->cache + (size_t)l * (size_t)S->cache_k * S->blob_bytes;
        int32_t* cids = S->cache_id.data() + (size_t)l * (size_t)S->cache_k;
        uint64_t* cst = S->cache_stamp.data() + (size_t)l * (size_t)S->cache_k;
        uint8_t* w[8];
        if (g_dbg) std::fprintf(stderr, "[cache] l=%d k=%d blob=%zu base=%p\n", l, S->cache_k, S->blob_bytes, (void*) cbase), std::fflush(stderr);
        for (int ei = 0; ei < NU; ++ei) {
            const int e = top_ids[ei];
            int slot = -1, victim = 0;
            uint64_t oldest = ~0ull;
            for (int c = 0; c < S->cache_k; ++c) {
                if (cids[c] == e) { slot = c; break; }
                if (cst[c] < oldest) { oldest = cst[c]; victim = c; }
            }
            if (slot >= 0) {
                w[ei] = cbase + (size_t)slot * S->blob_bytes;
                cst[slot] = ++g_stamp;
                ++S->cache_hits;
                continue;
            }
            w[ei] = cbase + (size_t)victim * S->blob_bytes;
            cids[victim] = e;
            cst[victim] = ++g_stamp;
            const auto tc0 = std::chrono::steady_clock::now();
            if (cudaMemcpyAsync(w[ei], ex.gu + (size_t)e * ex.gu_stride, S->blob_bytes,
                                cudaMemcpyHostToDevice, (cudaStream_t) S->copy_stream) != cudaSuccess) {
                err = "expert blob copy failed"; return false;
            }
            if (cudaEventRecord((cudaEvent_t) S->ev_copy[ei], (cudaStream_t) S->copy_stream) != cudaSuccess ||
                cudaStreamWaitEvent((cudaStream_t) 0, (cudaEvent_t) S->ev_copy[ei], 0) != cudaSuccess) {
                err = "expert copy event failed"; return false;
            }
            if (g_prof) {
                copy_ms += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count() * 1e3;
                copy_bytes += (long) S->blob_bytes;
            }
            ++S->cache_uploads;
        }
        for (int ei = 0; ei < NU; ++ei) {
            const int e = top_ids[ei];
            K::iq_mmvq(10, w[ei], S->actq, S->guout, NE, 2 * NFF_E, 1, nullptr);
            gelu_mul_k<<<(NFF_E + 255) / 256, 256>>>(S->guout, S->guout + NFF_E, S->eact, NFF_E);
            quant_rows(*S, S->eact, S->eactq, NFF_E);
            K::iq_mmvq(2, w[ei] + gu_bytes, S->eactq, S->edown, NFF_E, NE, 1, nullptr);
            acc_expert_k<<<(NE + 255) / 256, 256>>>(S->acc, S->edown, top_wts[ei], dn_scale[(size_t)e], NE);
            LCK_OR_FAIL();
        }
    } else {
        for (int ei = 0; ei < NU; ++ei) {
            const int e = top_ids[ei];
            const auto tc0 = std::chrono::steady_clock::now();
            if (!upload_b(ex.gu + (size_t)e * ex.gu_stride, S->dgu, gu_bytes) ||
                !upload_b(ex.dn + (size_t)e * ex.dn_stride, S->ddn, dn_bytes)) {
                err = "expert slice upload failed"; return false;
            }
            if (g_prof) {
                copy_ms += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count() * 1e3;
                copy_bytes += (long)(gu_bytes + dn_bytes);
            }
            K::iq_mmvq(10, S->dgu, S->actq, S->guout, NE, 2 * NFF_E, 1, nullptr);
            gelu_mul_k<<<(NFF_E + 255) / 256, 256>>>(S->guout, S->guout + NFF_E, S->eact, NFF_E);
            quant_rows(*S, S->eact, S->eactq, NFF_E);
            K::iq_mmvq(2, S->ddn, S->eactq, S->edown, NFF_E, NE, 1, nullptr);
            acc_expert_k<<<(NE + 255) / 256, 256>>>(S->acc, S->edown, top_wts[ei], dn_scale[(size_t)e], NE);
            LCK_OR_FAIL();
        }
    }
    PBOUND(8);

    // Normen + Residual + layer_output_scale -> inp
    rms_norm_k<<<1, 256>>>(S->acc, d.post_ffw_norm_2, S->acc, NE, (float)g.rms_eps);
    add_k<<<(NE + 255) / 256, 256>>>(S->cur, S->acc, S->cur, NE);
    rms_norm_k<<<1, 256>>>(S->cur, d.post_ffw_norm, S->cur, NE, (float)g.rms_eps);
    add_k<<<(NE + 255) / 256, 256>>>(S->cur, S->tmp, S->cur, NE);
    float os = 1.0f;   // der Skalar liegt auf dem Geraet; ein einziger Download, dann wie im Harness
    if (cudaMemcpy(&os, d.out_scale, 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "out_scale download failed"; return false; }
    scale_scalar_k<<<(NE + 255) / 256, 256>>>(S->cur, S->inp, NE, os);
    LCK_OR_FAIL();
    PBOUND(9);
    if (g_prof) {
        if (cudaEventSynchronize(ev[NSEC]) != cudaSuccess) { err = "prof sync failed"; return false; }
        for (int i = 0; i < NSEC; ++i) {
            float m = 0.0f;
            cudaEventElapsedTime(&m, ev[i], ev[i + 1]);
            sec_ms[i] += m;
        }
        ++sec_n;
    }
    return true;
}

// output_norm + gebundener lm_head (token_embd auf dem Geraet, 8192er-Brocken) + Softcap
bool head_logits(State* S, const float* output_norm_host, float* logits_host, std::string& err) {
    const strata::core::Gemma4Geometry& g = S->g;
    const int NE = (int) g.n_embd;
    const auto th0 = std::chrono::steady_clock::now();
    if (g_prof) cudaStreamSynchronize((cudaStream_t) S->stream);
    if (!S->token_embd) { err = "token_embd not on device"; return false; }
    if (!upload_b(output_norm_host, S->normw, (size_t)NE * 4)) { err = "output_norm upload failed"; return false; }
    rms_norm_k<<<1, 256>>>(S->inp, S->normw, S->cur, NE, (float)g.rms_eps);
    quant_rows(*S, S->cur, S->xq, NE);
    const int tok_type = 8;   // token_embd ist Q8_0 in diesem Modell (gemessen, kernel-map.md)
    const size_t rb = Q::row_bytes(tok_type, NE);
    const float inv_cap = (float)(1.0 / g.softcap);
    for (long long v0 = 0; v0 < g.n_vocab; v0 += 8192) {
        const int rows = (int)std::min<long long>(8192, g.n_vocab - v0);
        K::iq_mmvq(tok_type, S->token_embd + (size_t)v0 * rb, S->xq, S->chunk, NE, rows, 1, nullptr);
        softcap_k<<<(rows + 255) / 256, 256>>>(S->chunk, S->chunk, rows, inv_cap, (float)g.softcap);
        if (cudaMemcpy(S->logits + v0, S->chunk, (size_t)rows * 4, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            err = "logit chunk copy failed"; return false;
        }
    }
    LCK_OR_FAIL();
    if (cudaMemcpy(logits_host, S->logits, (size_t)g.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "logits download failed"; return false;
    }
    if (g_prof)
        prof_host("head_logits (lm_head)", std::chrono::duration<double>(std::chrono::steady_clock::now() - th0).count() * 1e3);
    return true;
}

}  // namespace strata::gemma4::gpu
