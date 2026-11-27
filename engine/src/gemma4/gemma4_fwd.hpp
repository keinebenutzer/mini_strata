// src/gemma4/gemma4_fwd.hpp - Phase-2 bridge: the reference forward (copied from gemma4_ref.cpp, which stays
// untouched) wired into the engine path, onto the weights and the expert placement gemma4_main.cpp already
// loaded.  Header-only; gemma4_main.cpp includes it and runs it for --tokens.
//
// The arithmetic is the reference's, line for line (its gemma4.cpp citations live in gemma4_ref.cpp): the same
// scalar dequantizer (strata/quant/dequant.hpp), the same F16-rounded KV cache, the same NEOX RoPE, the same
// router / top-k / renormalisation, the same tied lm head and softcap.  What differs is where the routed
// experts' bytes come from: gemma4_main.cpp has already copied them into its host arena, gate_up slice + down
// slice back to back per expert, so an expert view here carries an explicit plane stride and the expert index
// its base pointer stands for (`plane` / `first` in Weights).  Experts that stayed in the file (--no-place, or
// a layer the card refused, or a VRAM slot this CPU forward cannot read) keep the file's own layout.
#pragma once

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
#include <vector>

namespace strata::gemma4::fwd {

using strata::GgufModel;
using strata::TensorInfo;
using strata::core::Gemma4Geometry;

// ---------------------------------------------------------------- half (KV cache is F16, like llama.cpp's default cache type)

inline uint16_t f32_to_f16_bits(float x) {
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

inline float f16_bits_to_f32(uint16_t h) {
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

// One tensor slice, addressed row by row.  GGML order: ne[0] is contiguous, so a row is one output unit of a
// matvec.  `plane` is the stride of one slice of a 3-D tensor: 0 means the file's own layout (ne1 * rbytes);
// an arena view sets it to the placement's per-expert stride (gate_up slice + down slice) and `first` to the
// expert index the base pointer stands for.
struct Weights {
    const uint8_t* p = nullptr;
    int64_t ne0 = 0, ne1 = 0, ne2 = 0;
    int type = 0;
    int64_t rbytes = 0;
    int64_t plane = 0;
    int64_t first = 0;

    int64_t row_bytes() const { return rbytes; }
    int64_t plane_bytes() const { return plane ? plane : ne1 * rbytes; }
    const uint8_t* row(int64_t o) const { return p + o * rbytes; }
    const uint8_t* row(int64_t slice, int64_t o) const { return p + (slice - first) * plane_bytes() + o * rbytes; }
};

// What gemma4_main.cpp hands over for one layer's routed experts: the file tensors' data (as the layout check
// found them) and, when the host arena holds some of them, the arena base plus the first expert it holds.
struct ExpertPlacement {
    const uint8_t* gu_file = nullptr;   // blk.L.ffn_gate_up_exps.weight, whole tensor
    const uint8_t* dn_file = nullptr;   // blk.L.ffn_down_exps.weight, whole tensor
    int gu_type = 0, dn_type = 0;       // strata::quant::Type as int
    int64_t gu_slice = 0, dn_slice = 0, stride = 0;   // bytes; stride = gu_slice + dn_slice
    const uint8_t* host = nullptr;      // arena base of this layer's host experts (null: nothing placed)
    int64_t host_first = 0;             // first expert index the arena holds
};

// ---------------------------------------------------------------- dot products

inline float dot_f32(const float* a, const float* b, int64_t n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

inline float dot_f16(const uint16_t* a, const float* b, int64_t n) {
    float s = 0;
    for (int64_t i = 0; i < n; ++i) s += f16_bits_to_f32(a[i]) * b[i];
    return s;
}

// Dequantize one row with the engine's scalar reference dequantizer, then dot in F32.  `scratch` holds ne0 floats.
inline float dot_row(const Weights& w, const uint8_t* row, const float* x, float* scratch) {
    if (w.type == (int) strata::quant::Type::F32) return dot_f32((const float*) row, x, w.ne0);
    if (w.type == (int) strata::quant::Type::F16) return dot_f16((const uint16_t*) row, x, w.ne0);
    if (!strata::quant::dequant_row((strata::quant::Type) w.type, row, scratch, w.ne0)) {
        fprintf(stderr, "strata-gemma4-fwd: no reference dequantizer for tensor type %d\n", w.type);
        exit(2);
    }
    return dot_f32(scratch, x, w.ne0);
}

// y[ne1] = W * x  (W is [ne0, ne1], x is [ne0]).
inline void matvec(const Weights& w, const float* x, float* y) {
    #pragma omp parallel for schedule(dynamic) firstprivate(y)
    for (int64_t o = 0; o < w.ne1; ++o) {
        std::vector<float> scratch((size_t) w.ne0);
        y[o] = dot_row(w, w.row(o), x, scratch.data());
    }
}

// Same for one slice of a 3-D tensor (one expert of a fused MoE tensor, file or arena view).
inline void matvec_slice(const Weights& w, int64_t slice, const float* x, float* y, int64_t o0, int64_t o1) {
    #pragma omp parallel for schedule(dynamic) firstprivate(y)
    for (int64_t o = o0; o < o1; ++o) {
        std::vector<float> scratch((size_t) w.ne0);
        y[o - o0] = dot_row(w, w.row(slice, o), x, scratch.data());
    }
}

// ---------------------------------------------------------------- norms, activations

// ggml rms_norm: x / sqrt(mean(x^2) + eps);  `w` may be null (V-norm and the router have no weight).
inline void rms_norm(const float* x, int64_t n, float eps, const float* w, float* y) {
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

inline void softmax(const float* x, int64_t n, float* y) {
    float max = -INFINITY;
    for (int64_t i = 0; i < n; ++i) if (x[i] > max) max = x[i];
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) { y[i] = expf(x[i] - max); sum += y[i]; }
    const float inv = (float) (1.0 / sum);
    for (int64_t i = 0; i < n; ++i) y[i] *= inv;
}

// ---------------------------------------------------------------- NEOX RoPE
//
// ggml_rope_impl with the NEOX branch, freq_scale = attn_factor = 1, no yarn (the file has no rope.scaling
// key), freq_factors = blk.rope_freqs for the full-attention layers; n_rot == head_dim on every layer.
inline void rope_neox(float* v, int64_t n_rot, double base, const float* ff, int64_t pos) {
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

// ---------------------------------------------------------------- parity switches (same knobs as the reference)
static bool g_fa16 = false;       // --fa16: reproduce ggml-cpu's F16 conversion of Q / probs in attention
static bool g_routerdump = false; // --routerdump: the selected experts and the 8./9. gap per layer

// ---------------------------------------------------------------- model

struct Layer {
    Weights attn_norm, post_attn_norm;
    Weights attn_q, attn_q_norm, attn_k, attn_k_norm, attn_v, attn_out;
    Weights ffn_norm, ffn_gate, ffn_up, ffn_down;
    Weights post_ffw_norm, post_ffw_norm_1, post_ffw_norm_2, pre_ffw_norm_2;
    Weights gate_inp, gate_inp_scale, gate_up_exps, down_exps, down_exps_scale, out_scale;
    Weights gu_host, dn_host;      // the arena views of the host-placed experts (p null: none)
    int64_t host_first = INT64_MAX;   // expert index the arena starts at; INT64_MAX: everything from the file
    bool swa = false;
    int64_t head_dim = 0, head_kv = 0, n_rot = 0;
    double rope_base = 0.0;
};

struct Model {
    Gemma4Geometry g;
    // The opened GGUF owns the mmap every Weights.p points into - gemma4_main.cpp's `model` has to outlive this.
    GgufModel* file = nullptr;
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

inline bool load_w(const GgufModel& m, const std::string& name, Weights& w, std::string& err,
                   bool optional_ok = false) {
    size_t shard = 0;
    const TensorInfo* t = m.find(name, &shard);
    if (!t) {
        if (optional_ok) return true;
        err = "missing tensor '" + name + "'";
        return false;
    }
    w.ne0 = t->shape.size() > 0 ? (int64_t) t->shape[0] : 1;
    w.ne1 = t->shape.size() > 1 ? (int64_t) t->shape[1] : 1;
    w.ne2 = t->shape.size() > 2 ? (int64_t) t->shape[2] : 1;
    w.type = (int) t->type;
    w.rbytes = (int64_t) strata::quant::row_bytes(w.type, w.ne0);
    if (w.rbytes <= 0) {
        err = "tensor '" + name + "' (" + t->type_name() + "): unknown type or ne0 not a whole number of blocks";
        return false;
    }
    w.p = m.shard(shard).tensor_data(*t);
    return true;
}

// Attach the forward to an already-opened model and gemma4_main.cpp's placement.  The dense side is addressed
// straight from the mmap (as in the reference); the routed experts come from the host arena where the placement
// put them and from the file where it did not.
inline bool build_model(GgufModel& m, const Gemma4Geometry& g, const std::vector<ExpertPlacement>& ep,
                        Model& M, int64_t capacity, std::string& err) {
    M.file = &m;
    M.g = g;
    M.layers.resize((size_t) g.n_layers);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        Layer& L = M.layers[(size_t) l];
        L.swa      = g.is_swa_layer(l);
        L.head_dim = g.head_dim(l);
        L.head_kv  = g.n_head_kv(l);
        L.n_rot    = g.n_rot(l);
        L.rope_base= g.rope_base(l);
        if (!load_w(m, p + "attn_norm.weight", L.attn_norm, err)) return false;
        if (!load_w(m, p + "post_attention_norm.weight", L.post_attn_norm, err)) return false;
        if (!load_w(m, p + "attn_q.weight", L.attn_q, err)) return false;
        if (!load_w(m, p + "attn_q_norm.weight", L.attn_q_norm, err)) return false;
        if (!load_w(m, p + "attn_k.weight", L.attn_k, err)) return false;
        if (!load_w(m, p + "attn_k_norm.weight", L.attn_k_norm, err)) return false;
        if (!load_w(m, p + "attn_v.weight", L.attn_v, err, /*optional_ok*/ true)) return false;   // full layers: absent
        if (!load_w(m, p + "attn_output.weight", L.attn_out, err)) return false;
        if (!load_w(m, p + "ffn_norm.weight", L.ffn_norm, err)) return false;
        if (!load_w(m, p + "ffn_gate.weight", L.ffn_gate, err)) return false;
        if (!load_w(m, p + "ffn_up.weight", L.ffn_up, err)) return false;
        if (!load_w(m, p + "ffn_down.weight", L.ffn_down, err)) return false;
        if (!load_w(m, p + "post_ffw_norm.weight", L.post_ffw_norm, err)) return false;
        if (!load_w(m, p + "post_ffw_norm_1.weight", L.post_ffw_norm_1, err)) return false;
        if (!load_w(m, p + "post_ffw_norm_2.weight", L.post_ffw_norm_2, err)) return false;
        if (!load_w(m, p + "pre_ffw_norm_2.weight", L.pre_ffw_norm_2, err)) return false;
        if (!load_w(m, p + "ffn_gate_inp.weight", L.gate_inp, err)) return false;
        if (!load_w(m, p + "ffn_gate_inp.scale", L.gate_inp_scale, err)) return false;
        if (!load_w(m, p + "ffn_gate_up_exps.weight", L.gate_up_exps, err)) return false;
        if (!load_w(m, p + "ffn_down_exps.weight", L.down_exps, err)) return false;
        if (!load_w(m, p + "ffn_down_exps.scale", L.down_exps_scale, err)) return false;
        if (!load_w(m, p + "layer_output_scale.weight", L.out_scale, err)) return false;
        if (L.attn_q.ne1 != g.n_head * L.head_dim || L.attn_k.ne1 != L.head_kv * L.head_dim) {
            err = "layer " + std::to_string(l) + ": Q/K widths do not match the geometry";
            return false;
        }
        if (L.gate_up_exps.ne1 != 2 * g.n_ff_expert || L.gate_up_exps.ne2 != g.n_expert) {
            err = "layer " + std::to_string(l) + ": fused expert tensor is not [n_embd, 2*n_ff_expert, n_expert]";
            return false;
        }
        // the placement's expert views (gemma4_main.cpp checked the slices against the tensor sizes already)
        const ExpertPlacement& x = ep[(size_t) l];
        if (!x.gu_file || !x.dn_file || x.stride != x.gu_slice + x.dn_slice) {
            err = "layer " + std::to_string(l) + ": the expert placement does not carry its file tensors";
            return false;
        }
        if (x.gu_slice != L.gate_up_exps.plane_bytes() || x.dn_slice != L.down_exps.plane_bytes()) {
            err = "layer " + std::to_string(l) + ": the placement's expert slices differ from the file layout";
            return false;
        }
        if (x.host) {
            L.gu_host.p = x.host;
            L.gu_host.ne0 = g.n_embd; L.gu_host.ne1 = 2 * g.n_ff_expert; L.gu_host.ne2 = g.n_expert;
            L.gu_host.type = x.gu_type;
            L.gu_host.rbytes = (int64_t) strata::quant::row_bytes(L.gu_host.type, g.n_embd);
            L.gu_host.plane = x.stride;
            L.gu_host.first = x.host_first;
            L.dn_host.p = x.host + x.gu_slice;
            L.dn_host.ne0 = g.n_ff_expert; L.dn_host.ne1 = g.n_embd; L.dn_host.ne2 = g.n_expert;
            L.dn_host.type = x.dn_type;
            L.dn_host.rbytes = (int64_t) strata::quant::row_bytes(L.dn_host.type, g.n_ff_expert);
            L.dn_host.plane = x.stride;
            L.dn_host.first = x.host_first;
            if (L.gu_host.rbytes <= 0 || L.dn_host.rbytes <= 0) {
                err = "layer " + std::to_string(l) + ": unknown expert quant type";
                return false;
            }
            L.host_first = x.host_first;
        }
    }
    if (!load_w(m, "token_embd.weight", M.tok_embd, err)) return false;
    if (!load_w(m, "output_norm.weight", M.output_norm, err)) return false;
    if (!load_w(m, "rope_freqs.weight", M.rope_freqs, err)) return false;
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

// One decoder layer.  `inp` is the residual stream (n_embd); it is overwritten with the layer output.
// Scratch buffers are passed in to keep the allocation out of the loop.
inline void forward_layer(Model& M, int64_t l, float* inp, int64_t pos,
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
    //      down [n_ff_expert, n_embd, n_expert], then per-expert ffn_down_exps.scale[e].
    //      The view follows the placement: host-arena blob when this expert was placed there, else the file. ----
    std::fill(acc.begin(), acc.begin() + n_embd, 0.0f);
    for (int64_t e_i = 0; e_i < k; ++e_i) {
        const int64_t e = idx[(size_t) e_i];
        const bool host = e >= L.host_first;
        const Weights& gu = host ? L.gu_host : L.gate_up_exps;
        const Weights& dn = host ? L.dn_host : L.down_exps;
        matvec_slice(gu, e, act.data(), a.data(), 0, g.n_ff_expert);
        matvec_slice(gu, e, act.data(), b.data(), g.n_ff_expert, 2 * g.n_ff_expert);
        for (int64_t i = 0; i < g.n_ff_expert; ++i) eact[i] = gelu_tanh(a[i]) * b[i];
        matvec_slice(dn, e, eact.data(), edown.data(), 0, n_embd);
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

// One token: embedding -> all layers -> output_norm -> tied lm_head -> softcap.
inline void forward_token(Model& M, int64_t tok, int64_t pos, std::vector<float>& inp,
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
            fprintf(stderr, "strata-gemma4-fwd: no reference dequantizer for token_embd type %d\n", M.tok_embd.type);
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

// ---------------------------------------------------------------- the --tokens driver
//
// Greedy over the prompt tokens, then `n_decode` argmax continuations; one line per position in the
// reference's format: argmax token + logit + logprob + the top-k list.  Returns the process exit code.
inline int generate_tokens(Model& M, const std::vector<int64_t>& toks, int64_t n_decode, int topk) {
    const Gemma4Geometry& g = M.g;
    const int64_t n = g.n_embd;
    std::vector<float> inp(n), cur(n), q((size_t) g.n_head * g.head_dim_full), kraw((size_t) g.n_head * g.head_dim_full),
        vraw((size_t) g.n_head * g.head_dim_full), attn((size_t) g.n_head * g.head_dim_full),
        scores((size_t) std::max<int64_t>(g.n_expert, M.capacity + 1)), probs((size_t) std::max<int64_t>(g.n_expert, M.capacity + 1)),
        a((size_t) std::max(g.n_ff_shared, g.n_ff_expert)), b((size_t) std::max(g.n_ff_shared, g.n_ff_expert)),
        act((size_t) std::max<int64_t>(n, g.n_ff_expert)), tmp(n), acc(n), router(n), logits(g.n_vocab),
        eact((size_t) g.n_ff_expert), edown(n);

    std::vector<int64_t> seq = toks;
    const int64_t n_prompt = (int64_t) toks.size();   // seq grows while decoding - the loop bound must not follow it
    int64_t pos = 0;

    for (int64_t step = 0; step < n_prompt + n_decode; ++step) {
        int64_t tok;
        if (step < n_prompt) tok = seq[(size_t) step];
        else tok = seq.back();
        forward_token(M, tok, pos, inp, cur, q, kraw, vraw, attn, scores, probs, a, b, act, tmp, acc, router, eact, edown, logits);

        // top-k of this position: a min-heap of the k largest seen so far, so top[0] is the weakest of them.
        auto less_val = [](const std::pair<float, int64_t>& a, const std::pair<float, int64_t>& b) { return a.first < b.first; };
        std::vector<std::pair<float, int64_t>> top;
        top.reserve((size_t) topk + 1);
        float max_logit = -INFINITY, max_abs = 0.0f;
        int64_t max_id = -1;
        for (int64_t i = 0; i < g.n_vocab; ++i) {
            const float v = logits[i];
            if (!(v == v)) { fprintf(stderr, "strata-gemma4-fwd: NaN in logits at pos %lld vocab %lld\n", (long long) pos, (long long) i); return 3; }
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

        if (step + 1 >= n_prompt + n_decode) break;
        // greedy: the next token is the argmax of this position
        seq.push_back(max_id);
        ++pos;
    }
    return 0;
}

}  // namespace strata::gemma4::fwd
