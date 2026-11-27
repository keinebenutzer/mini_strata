// gemma4_ref.cpp - Phase-3 reference forward for Gemma 4 MoE (CPU, everything F32).
//
// Purpose: a slow but semantically exact forward that produces the model's logits, so the engine's own
// kernels can be measured against it.  The order of operations, the formulas and the tensor views follow
// the running reference implementation atomic llama.cpp `src/models/gemma4.cpp` (694 lines) plus the
// shared builders it calls (`llama-graph.cpp`); the line numbers of that file are quoted in the comments
// so every step here can be traced back.  Nothing here is shared with the engine's CUDA path.
//
// Semantics copied from gemma4.cpp:
//   1141  embedding = token_embd[tok] * sqrt(n_embd)
//   240-306  per layer: attn_norm -> QKV -> QK-norm -> NEOX-RoPE -> attention -> wo -> post_attention_norm
//            -> residual -> dense FFN + MoE -> post_ffw_norm_1/_2 -> post_ffw_norm -> residual
//            -> layer_output_scale
//   322-333  full-attention layers have no attn_v tensor: V is the *unnormed* K projection result
//   363-412  router: rms_norm(attn_out)/sqrt(n_embd) * ffn_gate_inp.scale -> ffn_gate_inp -> softmax
//   415-505  build_moe_ffn: top-8 argsort, weights renormalised by a clamped sum, fused gate_up views,
//            per-expert down scale, expert outputs weighted and summed
//   519-560  final: output_norm -> tied lm_head (token_embd) -> softcap 30*tanh(x/30)
//
// Quantized weights are dequantized with the engine's own scalar reference dequantizer
// (strata/quant/dequant.hpp - "the same arithmetic as ggml's dequantize_row_*", checked against ggml-cpu by
// the quant_parity test), so the quant formats are not re-implemented here.

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using strata::GgufModel;
using strata::MetaValue;
using strata::TensorInfo;
using strata::core::Gemma4Geometry;

// ---------------------------------------------------------------- half (KV cache is F16, like llama.cpp's default cache type)

uint16_t f32_to_f16_bits(float x) {
    if (!(x == x)) return 0x7FC0;              // NaN
    if (x >= 65504.0f) return 0x7BFF;
    if (x <= -65504.0f) return 0xFBFF;
    const union { float f; uint32_t u; } in{ x };
    uint32_t f = in.u;
    uint16_t sign = (uint16_t) ((f >> 16) & 0x8000);
    int32_t exp = (int32_t) ((f >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = f & 0x7FFFFF;
    if (exp <= 0) {                            // subnormal or zero
        if (exp < -10) return sign;
        mant |= 0x800000;
        const uint32_t shift = (uint32_t) (14 - exp);
        uint16_t h = (uint16_t) (mant >> shift);
        if ((mant >> (shift - 1)) & 1) h += 1;
        return (uint16_t) (sign | h);
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7BFF);
    uint16_t h = (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
    if (mant & 0x1000) h += 1;                // round to nearest even-ish (ties up, as ggml's does)
    return h;
}

float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    const uint32_t exp = (h >> 10) & 0x1F;
    const uint32_t mant = h & 0x3FF;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {                                  // subnormal
            int e = -1;
            uint32_t m = mant << 20;
            while (!(m & 0x800000)) { m <<= 1; --e; }
            m &= 0x7FFFFF;
            out = sign | ((uint32_t) (127 - 15 + e) << 23) | (m << 1);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    const union { uint32_t u; float f; } v{ out };
    return v.f;
}

// ---------------------------------------------------------------- weights

// One GGUF tensor, addressed row by row.  GGML order: ne[0] is contiguous, so a row is one output unit of
// a matvec and `plane()` is the stride of one slice of a 3-D tensor (one expert).
struct Weights {
    const uint8_t * p = nullptr;
    int64_t ne0 = 0, ne1 = 0, ne2 = 0;
    int type = 0;
    int64_t rbytes = 0;

    int64_t row_bytes() const { return rbytes; }
    int64_t plane_bytes() const { return ne1 * rbytes; }
    const uint8_t * row(int64_t o) const { return p + o * rbytes; }
    const uint8_t * row(int64_t slice, int64_t o) const { return p + slice * plane_bytes() + o * rbytes; }
};

// ---------------------------------------------------------------- dot products

float dot_f32(const float* a, const float* b, int64_t n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

float dot_f16(const uint16_t* a, const float* b, int64_t n) {
    float s = 0;
    for (int64_t i = 0; i < n; ++i) s += f16_bits_to_f32(a[i]) * b[i];
    return s;
}

// Dequantize one row with the engine's scalar reference dequantizer, then dot in F32.  `scratch` holds ne0 floats.
float dot_row(const Weights& w, const uint8_t* row, const float* x, float* scratch) {
    if (w.type == (int) strata::quant::Type::F32) return dot_f32((const float*) row, x, w.ne0);
    if (w.type == (int) strata::quant::Type::F16) return dot_f16((const uint16_t*) row, x, w.ne0);
    if (!strata::quant::dequant_row((strata::quant::Type) w.type, row, scratch, w.ne0)) {
        fprintf(stderr, "gemma4ref: no reference dequantizer for tensor type %d\n", w.type);
        exit(2);
    }
    return dot_f32(scratch, x, w.ne0);
}

// y[ne1] = W * x  (W is [ne0, ne1], x is [ne0]).
void matvec(const Weights& w, const float* x, float* y) {
    #pragma omp parallel for schedule(dynamic) firstprivate(y)
    for (int64_t o = 0; o < w.ne1; ++o) {
        std::vector<float> scratch((size_t) w.ne0);
        y[o] = dot_row(w, w.row(o), x, scratch.data());
    }
}

// ---- optional parity switches (see journal/gemma4-ref-parity.md) ----
// --fa16: llama.cpp computes kq = mul_mat(K_f16, Q_f32) and kqv = mul_mat(V_f16, probs_f32); ggml-cpu
//         converts the F32 operand to F16 first.  Set this to reproduce that rounding.
static bool g_fa16 = false;
// --routerdump: print the selected experts and the 8./9. gap of every layer's router.
static bool g_routerdump = false;

// Same for one slice of a 3-D tensor (one expert of a fused MoE tensor).
void matvec_slice(const Weights& w, int64_t slice, const float* x, float* y, int64_t o0, int64_t o1) {
    #pragma omp parallel for schedule(dynamic) firstprivate(y)
    for (int64_t o = o0; o < o1; ++o) {
        std::vector<float> scratch((size_t) w.ne0);
        y[o - o0] = dot_row(w, w.row(slice, o), x, scratch.data());
    }
}

// ---------------------------------------------------------------- norms, activations

// ggml rms_norm: x / sqrt(mean(x^2) + eps);  `w` may be null (V-norm and the router have no weight).
void rms_norm(const float* x, int64_t n, float eps, const float* w, float* y) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) sum += (double) x[i] * (double) x[i];
    const float scale = (float) (1.0 / sqrt(sum / (double) n + (double) eps));
    if (w) { for (int64_t i = 0; i < n; ++i) y[i] = x[i] * scale * w[i]; }
    else     { for (int64_t i = 0; i < n; ++i) y[i] = x[i] * scale; }
}

// ggml_gelu == tanh approximation (ggml-common.h gelu()); Gemma 4 uses it for both FFN branches.
inline float gelu_tanh(float x) {
    const float c = 0.7978845608028654f;   // sqrt(2/pi)
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}

void softmax(const float* x, int64_t n, float* y) {
    float max = -INFINITY;
    for (int64_t i = 0; i < n; ++i) if (x[i] > max) max = x[i];
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) { y[i] = expf(x[i] - max); sum += y[i]; }
    const float inv = (float) (1.0 / sum);
    for (int64_t i = 0; i < n; ++i) y[i] *= inv;
}

// ---------------------------------------------------------------- NEOX RoPE
//
// ggml_rope_impl (ggml.c ~4266) with the NEOX branch and freq_scale = attn_factor = 1, yarn ext_factor = 0
// (the file has no rope.scaling key), freq_factors = blk.rope_freqs for the full-attention layers:
//   theta_j = pos * base^(-2j/n_rot) / ff[j]      (j < n_rot/2)
//   out[j]        = x[j]        * cos - x[j+n_rot/2] * sin     <- NEOX pairing, not GPT-NeoX-half-rotate
//   out[j+n_rot/2]= x[j]        * sin + x[j+n_rot/2] * cos
// n_rot == head_dim on every layer, so all head dims are rotated.  theta is advanced multiplicatively,
// exactly like ggml_rope_cache_init does.
void rope_neox(float* v, int64_t n_rot, double base, const float* ff, int64_t pos) {
    const float theta_scale = (float) pow(base, -2.0 / (double) n_rot);
    const int64_t half = n_rot / 2;
    float theta = (float) pos;
    for (int64_t j = 0; j < half; ++j, theta *= theta_scale) {
        const float th = ff ? theta / ff[j] : theta;
        const float c = cosf(th), s = sinf(th);
        const float x0 = v[j], x1 = v[j + half];
        v[j]        = x0 * c - x1 * s;
        v[j + half] = x0 * s + x1 * c;
    }
}

// ---------------------------------------------------------------- model

struct Layer {
    Weights attn_norm, post_attn_norm;
    Weights attn_q, attn_q_norm, attn_k, attn_k_norm, attn_v, attn_out;
    Weights ffn_norm, ffn_gate, ffn_up, ffn_down;
    Weights post_ffw_norm, post_ffw_norm_1, post_ffw_norm_2, pre_ffw_norm_2;
    Weights gate_inp, gate_inp_scale, gate_up_exps, down_exps, down_exps_scale, out_scale;
    bool swa = false;
    int64_t head_dim = 0, head_kv = 0, n_rot = 0;
    double rope_base = 0.0;
};

struct Model {
    Gemma4Geometry g;
    // The opened GGUF owns the mmap every Weights.p points into - it has to outlive the weights.
    std::unique_ptr<GgufModel> file;
    std::vector<Layer> layers;
    Weights tok_embd, output_norm, rope_freqs;
    std::vector<float> kv;      // per layer: [head_kv][capacity][head_dim], F16-rounded, K then V
    std::vector<int64_t> kv_stride;
    int64_t capacity = 0;

    const float* kv_k(int64_t l, int64_t h, int64_t p) const {
        const float* base = kv.data() + kv_stride[l];
        return base + ((h * capacity + p) * layers[l].head_dim);
    }
    float* kv_k(int64_t l, int64_t h, int64_t p) {
        float* base = kv.data() + kv_stride[l];
        return base + ((h * capacity + p) * layers[l].head_dim);
    }
    const float* kv_v(int64_t l, int64_t h, int64_t p) const {
        const float* base = kv.data() + kv_stride[l] + layers[l].head_kv * capacity * layers[l].head_dim;
        return base + ((h * capacity + p) * layers[l].head_dim);
    }
    float* kv_v(int64_t l, int64_t h, int64_t p) {
        float* base = kv.data() + kv_stride[l] + layers[l].head_kv * capacity * layers[l].head_dim;
        return base + ((h * capacity + p) * layers[l].head_dim);
    }
};

const TensorInfo* need(const GgufModel& m, const std::string& name, size_t* shard, bool optional_ok = false) {
    const TensorInfo* t = m.find(name, shard);
    if (!t && !optional_ok) { fprintf(stderr, "gemma4ref: missing tensor '%s'\n", name.c_str()); exit(2); }
    return t;
}

Weights load(const GgufModel& m, const std::string& name, bool optional_ok = false) {
    Weights w;
    size_t shard = 0;
    const TensorInfo* t = need(m, name, &shard, optional_ok);
    if (!t) return w;
    w.ne0 = t->shape.size() > 0 ? (int64_t) t->shape[0] : 1;
    w.ne1 = t->shape.size() > 1 ? (int64_t) t->shape[1] : 1;
    w.ne2 = t->shape.size() > 2 ? (int64_t) t->shape[2] : 1;
    w.type = (int) t->type;
    w.rbytes = (int64_t) strata::quant::row_bytes(w.type, w.ne0);
    if (w.rbytes <= 0) {
        fprintf(stderr, "gemma4ref: tensor '%s' (%s [%lld, %lld, %lld]): unknown type or ne0 not a whole number of blocks\n",
                name.c_str(), t->type_name(), (long long) w.ne0, (long long) w.ne1, (long long) w.ne2);
        exit(2);
    }
    w.p = m.shard(shard).tensor_data(*t);
    return w;
}

bool load_model(const std::string& path, Model& M, int64_t capacity, std::string& err) {
    try {
        M.file = std::make_unique<GgufModel>(GgufModel::open(path));
    } catch (const std::exception& e) {
        err = std::string("cannot open the GGUF: ") + e.what();
        return false;
    }
    const GgufModel& m = *M.file;
    if (!strata::core::read_gemma4_geometry(m.meta(), M.g, err)) return false;
    const Gemma4Geometry& g = M.g;
    M.layers.resize((size_t) g.n_layers);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        Layer& L = M.layers[(size_t) l];
        L.swa      = g.is_swa_layer(l);
        L.head_dim = g.head_dim(l);
        L.head_kv  = g.n_head_kv(l);
        L.n_rot    = g.n_rot(l);
        L.rope_base= g.rope_base(l);
        L.attn_norm        = load(m, p + "attn_norm.weight");
        L.post_attn_norm   = load(m, p + "post_attention_norm.weight");
        L.attn_q           = load(m, p + "attn_q.weight");
        L.attn_q_norm      = load(m, p + "attn_q_norm.weight");
        L.attn_k           = load(m, p + "attn_k.weight");
        L.attn_k_norm      = load(m, p + "attn_k_norm.weight");
        L.attn_v           = load(m, p + "attn_v.weight", /*optional_ok*/ true);   // full layers: absent
        L.attn_out         = load(m, p + "attn_output.weight");
        L.ffn_norm         = load(m, p + "ffn_norm.weight");
        L.ffn_gate         = load(m, p + "ffn_gate.weight");
        L.ffn_up           = load(m, p + "ffn_up.weight");
        L.ffn_down         = load(m, p + "ffn_down.weight");
        L.post_ffw_norm    = load(m, p + "post_ffw_norm.weight");
        L.post_ffw_norm_1  = load(m, p + "post_ffw_norm_1.weight");
        L.post_ffw_norm_2  = load(m, p + "post_ffw_norm_2.weight");
        L.pre_ffw_norm_2   = load(m, p + "pre_ffw_norm_2.weight");
        L.gate_inp         = load(m, p + "ffn_gate_inp.weight");
        L.gate_inp_scale   = load(m, p + "ffn_gate_inp.scale");
        L.gate_up_exps     = load(m, p + "ffn_gate_up_exps.weight");
        L.down_exps        = load(m, p + "ffn_down_exps.weight");
        L.down_exps_scale  = load(m, p + "ffn_down_exps.scale");
        L.out_scale        = load(m, p + "layer_output_scale.weight");
        if (L.attn_q.ne1 != g.n_head * L.head_dim || L.attn_k.ne1 != L.head_kv * L.head_dim) {
            err = "layer " + std::to_string(l) + ": Q/K widths do not match the geometry";
            return false;
        }
        if (L.gate_up_exps.ne1 != 2 * g.n_ff_expert || L.gate_up_exps.ne2 != g.n_expert) {
            err = "layer " + std::to_string(l) + ": fused expert tensor is not [n_embd, 2*n_ff_expert, n_expert]";
            return false;
        }
    }
    M.tok_embd     = load(m, "token_embd.weight");
    M.output_norm  = load(m, "output_norm.weight");
    M.rope_freqs   = load(m, "rope_freqs.weight");
    if (M.rope_freqs.ne0 != g.head_dim_full / 2) {
        err = "rope_freqs is not head_dim_full/2";
        return false;
    }
    M.capacity = capacity;
    M.kv_stride.assign((size_t) g.n_layers, 0);
    int64_t total = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        M.kv_stride[(size_t) l] = total;
        total += 2 * g.n_head_kv(l) * capacity * g.head_dim(l);
    }
    M.kv.assign((size_t) total, 0.0f);
    return true;
}

// ---------------------------------------------------------------- one forward step

struct StepOut {
    std::vector<float> logits;   // [n_vocab], softcapped
};

// One decoder layer.  `inp` is the residual stream (n_embd); it is overwritten with the layer output.
// Scratch buffers are passed in to keep the allocation out of the loop.
void forward_layer(Model& M, int64_t l, float* inp, int64_t pos,
                   std::vector<float>& cur, std::vector<float>& q, std::vector<float>& kraw,
                   std::vector<float>& vraw, std::vector<float>& attn, std::vector<float>& scores,
                   std::vector<float>& probs, std::vector<float>& a, std::vector<float>& b,
                   std::vector<float>& act, std::vector<float>& tmp, std::vector<float>& acc,
                   std::vector<float>& router, std::vector<float>& eact, std::vector<float>& edown) {
    const Gemma4Geometry& g = M.g;
    const Layer& L = M.layers[(size_t) l];
    const int64_t n_embd = g.n_embd, n_head = g.n_head, hd = L.head_dim, nkv = L.head_kv;
    const float eps = (float) g.rms_eps;

    // ---- attn_norm (gemma4.cpp: build_norm(inpL, attn_norm, L2_NORM, true)) ----
    rms_norm(inp, n_embd, eps, L.attn_norm.p ? (const float*) L.attn_norm.p : nullptr, cur.data());

    // ---- Q: matvec, per-head RMSNorm with attn_q_norm, RoPE ----
    matvec(L.attn_q, cur.data(), q.data());
    for (int64_t h = 0; h < n_head; ++h) {
        float* vh = q.data() + h * hd;
        rms_norm(vh, hd, eps, (const float*) L.attn_q_norm.p, vh);
        if (!L.swa) rope_neox(vh, L.n_rot, L.rope_base, (const float*) M.rope_freqs.p, pos);
        else        rope_neox(vh, L.n_rot, L.rope_base, nullptr, pos);
    }

    // ---- K and V (gemma4.cpp:322-333: full layers have no attn_v, V is the raw K projection) ----
    matvec(L.attn_k, cur.data(), kraw.data());
    if (L.attn_v.p) matvec(L.attn_v, cur.data(), vraw.data());
    else            std::memcpy(vraw.data(), kraw.data(), sizeof(float) * (size_t) (nkv * hd));

    // K gets attn_k_norm + RoPE; V gets a weightless RMSNorm and no RoPE.
    for (int64_t h = 0; h < nkv; ++h) {
        float* kh = kraw.data() + h * hd;
        rms_norm(kh, hd, eps, (const float*) L.attn_k_norm.p, kh);
        if (!L.swa) rope_neox(kh, L.n_rot, L.rope_base, (const float*) M.rope_freqs.p, pos);
        else        rope_neox(kh, L.n_rot, L.rope_base, nullptr, pos);
        float* vh = vraw.data() + h * hd;
        rms_norm(vh, hd, eps, nullptr, vh);
        // KV cache in F16, like llama.cpp's default cache type.
        float* kd = M.kv_k(l, h, pos), *vd = M.kv_v(l, h, pos);
        for (int64_t d = 0; d < hd; ++d) kd[d] = f16_bits_to_f32(f32_to_f16_bits(kh[d]));
        for (int64_t d = 0; d < hd; ++d) vd[d] = f16_bits_to_f32(f32_to_f16_bits(vh[d]));
    }

    // ---- attention: scores = Q . K^T, softmax, out = V . probs.  kq_scale = 1.0 (no 1/sqrt(hd)). ----
    const int64_t lo = L.swa ? std::max<int64_t>(0, pos - g.sliding_window + 1) : 0;
    const int64_t ratio = n_head / nkv;
    std::fill(attn.begin(), attn.begin() + n_head * hd, 0.0f);
    if (g_fa16) {   // ggml-cpu evaluates mul_mat(F16 KV, F32 Q) with Q converted to F16
        for (int64_t i = 0; i < n_head * hd; ++i) q[i] = f16_bits_to_f32(f32_to_f16_bits(q[i]));
    }
    #pragma omp parallel for schedule(dynamic) firstprivate(scores, probs)
    for (int64_t h = 0; h < n_head; ++h) {
        const int64_t hkv = h / ratio;
        const float* qh = q.data() + h * hd;
        std::vector<float> sc((size_t) (pos + 1)), pr((size_t) (pos + 1));
        for (int64_t p = lo; p <= pos; ++p) sc[p - lo] = dot_f32(qh, M.kv_k(l, hkv, p), hd);
        softmax(sc.data(), pos - lo + 1, pr.data());
        if (g_fa16) {   // kqv = mul_mat(V_f16, probs_f32) -> probs are converted to F16 as well
            for (int64_t p = 0; p <= pos - lo; ++p) pr[p] = f16_bits_to_f32(f32_to_f16_bits(pr[p]));
        }
        float* oh = attn.data() + h * hd;
        for (int64_t p = lo; p <= pos; ++p) {
            const float* vp = M.kv_v(l, hkv, p);
            const float w = pr[p - lo];
            for (int64_t d = 0; d < hd; ++d) oh[d] += w * vp[d];
        }
    }

    // ---- wo, post_attention_norm, residual (gemma4.cpp: build_attn applies wo inside) ----
    matvec(L.attn_out, attn.data(), cur.data());
    rms_norm(cur.data(), n_embd, eps, (const float*) L.post_attn_norm.p, tmp.data());
    for (int64_t i = 0; i < n_embd; ++i) tmp[i] += inp[i];          // attn_out = normed + residual

    // ---- dense (shared) FFN branch: norm -> gate/up GLU(gelu_tanh) -> down -> post_ffw_norm_1 ----
    rms_norm(tmp.data(), n_embd, eps, (const float*) L.ffn_norm.p, cur.data());
    matvec(L.ffn_gate, cur.data(), a.data());
    matvec(L.ffn_up,   cur.data(), b.data());
    for (int64_t i = 0; i < g.n_ff_shared; ++i) act[i] = gelu_tanh(a[i]) * b[i];
    matvec(L.ffn_down, act.data(), cur.data());
    rms_norm(cur.data(), n_embd, eps, (const float*) L.post_ffw_norm_1.p, cur.data());

    // ---- MoE branch: input norm pre_ffw_norm_2 ----
    rms_norm(tmp.data(), n_embd, eps, (const float*) L.pre_ffw_norm_2.p, act.data());   // act = routed input

    // ---- router (gemma4.cpp:363-412): rms_norm(attn_out) / sqrt(n_embd) * gate_inp.scale -> gate_inp ----
    rms_norm(tmp.data(), n_embd, eps, nullptr, router.data());
    {
        const float inv = 1.0f / sqrtf((float) n_embd);
        const float* sc = (const float*) L.gate_inp_scale.p;
        for (int64_t i = 0; i < n_embd; ++i) router[i] *= sc[i] * inv;
    }
    matvec(L.gate_inp, router.data(), scores.data());               // [n_expert]
    softmax(scores.data(), g.n_expert, probs.data());

    // ---- top-k (ggml_argsort_top_k) + renormalised weights (llama-graph.cpp:2555-2575) ----
    const int64_t k = g.n_expert_used;
    std::vector<int64_t> idx((size_t) g.n_expert);
    for (int64_t i = 0; i < g.n_expert; ++i) idx[(size_t) i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int64_t a, int64_t b) { return probs[a] > probs[b]; });
    float wsum = 0.0f;
    std::vector<float> wts((size_t) k);
    for (int64_t i = 0; i < k; ++i) { wts[(size_t) i] = probs[idx[(size_t) i]]; wsum += wts[(size_t) i]; }
    if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;           // ggml_clamp(sum, 6.103515625e-5, inf)
    for (int64_t i = 0; i < k; ++i) wts[(size_t) i] /= wsum;

    if (g_routerdump) {
        fprintf(stderr, "router l%02d top8:", (int) l);
        for (int64_t i = 0; i < k; ++i)
            fprintf(stderr, " %lld(%.5f)", (long long) idx[i], wts[(size_t) i]);
        fprintf(stderr, " | 8./9.: p8=%.6f p9=%.6f gap=%.6f\n",
                probs[idx[k - 1]], probs[idx[k]], fabsf(probs[idx[k]] - probs[idx[k - 1]]));
    }

    // ---- experts: fused gate_up [n_embd, 2*n_ff_expert, n_expert]; gate = rows 0..n_ff-1, up = n_ff..2n_ff-1
    //      down [n_ff_expert, n_embd, n_expert], then per-expert ffn_down_exps.scale[e] ----
    std::fill(acc.begin(), acc.begin() + n_embd, 0.0f);
    for (int64_t e_i = 0; e_i < k; ++e_i) {
        const int64_t e = idx[(size_t) e_i];
        matvec_slice(L.gate_up_exps, e, act.data(), a.data(), 0, g.n_ff_expert);
        matvec_slice(L.gate_up_exps, e, act.data(), b.data(), g.n_ff_expert, 2 * g.n_ff_expert);
        for (int64_t i = 0; i < g.n_ff_expert; ++i) eact[i] = gelu_tanh(a[i]) * b[i];
        matvec_slice(L.down_exps, e, eact.data(), edown.data(), 0, n_embd);
        const float es = ((const float*) L.down_exps_scale.p)[e];
        const float w = wts[(size_t) e_i];
        for (int64_t i = 0; i < n_embd; ++i) acc[i] += w * es * edown[i];
    }
    rms_norm(acc.data(), n_embd, eps, (const float*) L.post_ffw_norm_2.p, acc.data());

    // ---- combine: dense + routed, post_ffw_norm, residual, layer_output_scale ----
    for (int64_t i = 0; i < n_embd; ++i) cur[i] = cur[i] + acc[i];
    rms_norm(cur.data(), n_embd, eps, (const float*) L.post_ffw_norm.p, cur.data());
    for (int64_t i = 0; i < n_embd; ++i) cur[i] += tmp[i];
    const float os = ((const float*) L.out_scale.p)[0];
    for (int64_t i = 0; i < n_embd; ++i) cur[i] *= os;
    std::memcpy(inp, cur.data(), sizeof(float) * (size_t) n_embd);
}

// One token: embedding -> 30 layers -> output_norm -> tied lm_head -> softcap.
void forward_token(Model& M, int64_t tok, int64_t pos, std::vector<float>& inp,
                   std::vector<float>& cur, std::vector<float>& q, std::vector<float>& kraw,
                   std::vector<float>& vraw, std::vector<float>& attn, std::vector<float>& scores,
                   std::vector<float>& probs, std::vector<float>& a, std::vector<float>& b,
                   std::vector<float>& act, std::vector<float>& tmp, std::vector<float>& acc,
                   std::vector<float>& router, std::vector<float>& eact, std::vector<float>& edown,
                   std::vector<float>& logits) {
    const Gemma4Geometry& g = M.g;
    // embedding, scaled by sqrt(n_embd) (gemma4.cpp:1141)
    {
        std::vector<float> scratch((size_t) g.n_embd);
        const float scale = sqrtf((float) g.n_embd);
        const uint8_t* r = M.tok_embd.row(tok);   // one row of token_embd = one vocabulary entry
        if (M.tok_embd.type == (int) strata::quant::Type::F32) {
            std::memcpy(scratch.data(), r, sizeof(float) * (size_t) g.n_embd);
        } else if (M.tok_embd.type == (int) strata::quant::Type::F16) {
            for (int64_t i = 0; i < g.n_embd; ++i) scratch[i] = f16_bits_to_f32(((const uint16_t*) r)[i]);
        } else if (!strata::quant::dequant_row((strata::quant::Type) M.tok_embd.type, r, scratch.data(), g.n_embd)) {
            fprintf(stderr, "gemma4ref: no reference dequantizer for token_embd type %d\n", M.tok_embd.type);
            exit(2);
        }
        for (int64_t i = 0; i < g.n_embd; ++i) inp[i] = scratch[i] * scale;
    }

    for (int64_t l = 0; l < g.n_layers; ++l) {
        forward_layer(M, l, inp.data(), pos, cur, q, kraw, vraw, attn, scores, probs, a, b, act, tmp, acc, router, eact, edown);
    }

    // output_norm + tied lm_head + softcap (gemma4.cpp:519-560)
    rms_norm(inp.data(), g.n_embd, (float) g.rms_eps, (const float*) M.output_norm.p, cur.data());
    matvec(M.tok_embd, cur.data(), logits.data());
    const float inv_cap = (float) (1.0 / g.softcap);
    for (int64_t i = 0; i < g.n_vocab; ++i) logits[i] = (float) g.softcap * tanhf(logits[i] * inv_cap);
}

// ---------------------------------------------------------------- driver

static bool flag(int argc, char** argv, const char* name) {
    for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], name)) return true;
    return false;
}

static int arg(int argc, char** argv, const char* name, const char* def = nullptr) {
    for (int i = 1; i + 1 < argc; ++i) if (!strcmp(argv[i], name)) return i + 1;
    if (def) { fprintf(stderr, "gemma4ref: %s is required\n", name); exit(2); }
    return -1;
}

} // namespace

int main(int argc, char** argv) {
    const int i_model = arg(argc, argv, "--model");
    const int i_toks  = arg(argc, argv, "--tokens");
    const int i_dec   = arg(argc, argv, "--decode", nullptr);
    const int i_top   = arg(argc, argv, "--top", nullptr);
    const int i_out   = arg(argc, argv, "--out", nullptr);
    const int i_cap   = arg(argc, argv, "--capacity", nullptr);
    const int i_dump  = arg(argc, argv, "--logitdump", nullptr);
    if (flag(argc, argv, "--fa16"))       g_fa16 = true;
    if (flag(argc, argv, "--routerdump")) g_routerdump = true;

    std::vector<int64_t> toks;
    {
        const char* s = argv[i_toks];
        while (*s) {
            char* end = nullptr;
            long v = strtol(s, &end, 10);
            if (end == s) { fprintf(stderr, "gemma4ref: bad --tokens near '%s'\n", s); return 2; }
            toks.push_back(v);
            s = end;
            while (*s == ',' || *s == ' ') ++s;
        }
    }
    const int64_t n_decode = i_dec > 0 ? atoll(argv[i_dec]) : 0;
    const int topk = i_top > 0 ? atoi(argv[i_top]) : 5;
    const int64_t capacity = i_cap > 0 ? atoll(argv[i_cap]) : 256;

    Model M;
    std::string err;
    if (!load_model(argv[i_model], M, capacity, err)) {
        fprintf(stderr, "gemma4ref: %s\n", err.c_str());
        return 1;
    }
    const Gemma4Geometry& g = M.g;
    printf("gemma4ref: n_embd=%lld n_layers=%lld n_vocab=%lld n_head=%lld head_dim(full/swa)=%lld/%lld "
           "head_kv=%lld..%lld experts=%lld/%lld n_ff(shared/expert)=%lld/%lld window=%lld "
           "rope_base=%g/%g softcap=%g rms_eps=%g\n",
           (long long) g.n_embd, (long long) g.n_layers, (long long) g.n_vocab, (long long) g.n_head,
           (long long) g.head_dim_full, (long long) g.head_dim_swa,
           (long long) M.layers[0].head_kv, (long long) M.layers[5].head_kv,
           (long long) g.n_expert, (long long) g.n_expert_used,
           (long long) g.n_ff_shared, (long long) g.n_ff_expert, (long long) g.sliding_window,
           g.rope_base_full, g.rope_base_swa, g.softcap, g.rms_eps);
    fflush(stdout);

    const int64_t n = g.n_embd;
    std::vector<float> inp(n), cur(n), q((size_t) g.n_head * g.head_dim_full), kraw((size_t) g.n_head * g.head_dim_full),
        vraw((size_t) g.n_head * g.head_dim_full), attn((size_t) g.n_head * g.head_dim_full),
        scores((size_t) std::max<int64_t>(g.n_expert, capacity + 1)), probs((size_t) std::max<int64_t>(g.n_expert, capacity + 1)),
        a((size_t) std::max(g.n_ff_shared, g.n_ff_expert)), b((size_t) std::max(g.n_ff_shared, g.n_ff_expert)),
        act((size_t) std::max<int64_t>(n, g.n_ff_expert)), tmp(n), acc(n), router(n), logits(g.n_vocab),
        eact((size_t) g.n_ff_expert), edown(n);

    std::vector<int64_t> seq = toks;
    const int64_t n_prompt = (int64_t) toks.size();   // seq grows while decoding - the loop bound must not follow it
    int64_t pos = 0;
    FILE* out = i_out > 0 ? fopen(argv[i_out], "wb") : nullptr;
    // --logitdump: one record per position - int64 pos, int64 n_vocab, then n_vocab float32 logits (native order).
    FILE* dump = i_dump > 0 ? fopen(argv[i_dump], "wb") : nullptr;
    std::vector<std::vector<std::pair<float, int64_t>>> report;

    for (int64_t step = 0; step < n_prompt + n_decode; ++step) {
        int64_t tok;
        if (step < n_prompt) tok = seq[(size_t) step];
        else tok = seq.back();
        forward_token(M, tok, pos, inp, cur, q, kraw, vraw, attn, scores, probs, a, b, act, tmp, acc, router, eact, edown, logits);

        if (dump) {
            fwrite(&pos,   sizeof(int64_t),        1, dump);
            fwrite(&g.n_vocab, sizeof(int64_t),    1, dump);
            fwrite(logits.data(), sizeof(float), (size_t) g.n_vocab, dump);
            fflush(dump);
        }

        // top-k of this position: a min-heap of the k largest seen so far, so top[0] is the weakest of them.
        auto less_val = [](const std::pair<float, int64_t>& a, const std::pair<float, int64_t>& b) { return a.first < b.first; };
        std::vector<std::pair<float, int64_t>> top;
        top.reserve((size_t) topk + 1);
        float max_logit = -INFINITY, max_abs = 0.0f;
        int64_t max_id = -1;
        for (int64_t i = 0; i < g.n_vocab; ++i) {
            const float v = logits[i];
            if (!(v == v)) { fprintf(stderr, "gemma4ref: NaN in logits at pos %lld vocab %lld\n", (long long) pos, (long long) i); return 3; }
            if (fabsf(v) > max_abs) max_abs = fabsf(v);
            if ((int) top.size() < topk) {
                top.push_back({ v, i });
                std::push_heap(top.begin(), top.end(), less_val);
            } else if (v > top[0].first) {
                std::pop_heap(top.begin(), top.end(), less_val);   // the weakest of the k moves to the back
                top.back() = { v, i };
                std::push_heap(top.begin(), top.end(), less_val);
            }
            if (v > max_logit) { max_logit = v; max_id = i; }
        }
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        // log_softmax of the top entries (comparable with the oracle's logprobs)
        double lse = 0.0;
        for (int64_t i = 0; i < g.n_vocab; ++i) lse += exp((double) logits[i] - (double) max_logit);
        const double log_lse = log(lse) + (double) max_logit;

        printf("pos %lld tok %lld logit %.6f logprob %.6f maxabs %.4f | top%d:",
               (long long) pos, (long long) max_id, max_logit, max_logit - log_lse, max_abs, topk);
        for (auto& t : top) printf(" %lld:%.4f(%.4f)", (long long) t.second, t.first, t.first - log_lse);
        printf("\n");
        fflush(stdout);
        if (out) {
            report.push_back(top);
            fprintf(out, "%lld %lld %.6f %.6f", (long long) pos, (long long) max_id, max_logit, max_logit - log_lse);
            for (auto& t : top) fprintf(out, " %lld:%.6f", (long long) t.second, t.first - log_lse);
            fprintf(out, "\n");
        }

        if (step + 1 >= n_prompt + n_decode) break;
        // greedy: the next token is the argmax of this position
        seq.push_back(max_id);
        ++pos;
    }
    if (out) fclose(out);
    if (dump) fclose(dump);
    return 0;
}
