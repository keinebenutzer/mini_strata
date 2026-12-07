// Experimental native MiniCPM5 MoE reference path. No llama.cpp runtime dependency.
// Model contract: OpenBMB MiniCPM5-15B-A2.5B and llama.cpp PR #32644.
#pragma once

#include "strata/artifact/dequant.hpp"
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::minicpm5 {
using Vec = std::vector<float>;

inline void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("MiniCPM5: " + msg);
}

inline const MetaValue* meta(const GgufFile& file, const std::string& key) {
    return file.get("minicpm5_moe." + key);
}
inline const MetaValue* scalar(const GgufFile& file, const std::string& key, int layer = -1) {
    const MetaValue* v = meta(file, key);
    if (v && v->type == MetaType::ARRAY) {
        require(layer >= 0 && static_cast<size_t>(layer) < v->items.size(), "invalid array: " + key);
        v = &v->items[static_cast<size_t>(layer)];
    }
    return v;
}
inline double number(const GgufFile& file, const std::string& key, double fallback = -1, int layer = -1) {
    const auto* v = scalar(file, key, layer);
    if (!v) {
        require(fallback >= 0, "missing minicpm5_moe." + key);
        return fallback;
    }
    require(v->is_num() && std::isfinite(v->num()), "invalid number: " + key);
    return v->num();
}
inline int integer(const GgufFile& file, const std::string& key, int fallback = -1, int layer = -1) {
    const double n = number(file, key, fallback, layer);
    require(n >= 0 && n <= std::numeric_limits<int>::max() && std::floor(n) == n, "invalid integer: " + key);
    return static_cast<int>(n);
}
inline std::string text(const GgufFile& file, const std::string& key, const std::string& fallback) {
    const auto* v = meta(file, key);
    if (!v) return fallback;
    require(v->type == MetaType::STRING, "invalid string: " + key);
    return v->s;
}

struct Geometry {
    int hidden = 0, layers = 0, heads = 0, kv_heads = 0, head_dim = 0, vocab = 0;
    int experts = 0, topk = 0, shared = 0, dense_layers = 0, ctx = 0, rotary = 0;
    float eps = 0, route_scale = 0, theta = 0, rope_factor = 1;
    bool route_norm = false;
    std::vector<int> ff;
    int qdim() const { return heads * head_dim; }
    int kvdim() const { return kv_heads * head_dim; }
    static Geometry read(const GgufFile& f) {
        const auto* arch = f.get("general.architecture");
        require(arch && arch->type == MetaType::STRING && arch->s == "minicpm5_moe", "expected general.architecture=minicpm5_moe");
        Geometry g;
        g.hidden = integer(f, "embedding_length"); g.layers = integer(f, "block_count");
        g.heads = integer(f, "attention.head_count", -1, 0); g.kv_heads = integer(f, "attention.head_count_kv", -1, 0);
        g.head_dim = integer(f, "attention.key_length", -1, 0);
        require(g.hidden > 0 && g.hidden <= 65536 && g.layers > 0 && g.layers <= 256 &&
                g.heads > 0 && g.heads <= 256 && g.kv_heads > 0 && g.kv_heads <= g.heads && g.heads % g.kv_heads == 0 &&
                g.head_dim > 0 && g.head_dim <= 1024, "invalid hidden/attention geometry");
        require(integer(f, "attention.value_length", g.head_dim, 0) == g.head_dim, "key/value head dimension mismatch");
        g.rotary = integer(f, "rope.dimension_count", g.head_dim);
        g.vocab = integer(f, "vocab_size", 0);
        if (!g.vocab) {
            const auto* tokens = f.get("tokenizer.ggml.tokens");
            require(tokens && tokens->type == MetaType::ARRAY && tokens->count <= 2000000, "missing vocabulary size");
            g.vocab = static_cast<int>(tokens->count);
        }
        g.ctx = integer(f, "context_length");
        g.experts = integer(f, "expert_count"); g.topk = integer(f, "expert_used_count");
        g.shared = integer(f, "expert_shared_count"); g.dense_layers = integer(f, "leading_dense_block_count");
        g.eps = static_cast<float>(number(f, "attention.layer_norm_rms_epsilon"));
        g.route_scale = static_cast<float>(number(f, "expert_weights_scale"));
        const auto route_norm = integer(f, "expert_weights_norm");
        require(route_norm == 0 || route_norm == 1, "expert_weights_norm must be boolean");
        g.route_norm = route_norm != 0;
        const int gating = integer(f, "expert_gating_func", 2);
        require(gating == 0 || gating == 2, "only sigmoid expert gating is implemented");
        require(integer(f, "expert_group_count", 1) <= 1 && integer(f, "expert_group_used_count", 1) <= 1,
                "grouped routing is not implemented");
        g.theta = static_cast<float>(number(f, "rope.freq_base"));
        const auto scaling = text(f, "rope.scaling.type", "none");
        require(scaling == "none" || scaling == "linear", "unsupported RoPE scaling: " + scaling);
        if (scaling == "linear") g.rope_factor = static_cast<float>(number(f, "rope.scaling.factor"));
        require(g.rotary > 0 && g.rotary <= g.head_dim && g.rotary % 2 == 0 &&
                g.vocab > 0 && g.vocab <= 2000000 && g.ctx > 0 && g.ctx <= 1048576 &&
                g.experts > 0 && g.experts <= 4096 && g.topk > 0 && g.topk <= g.experts &&
                g.shared >= 0 && g.shared <= 16 && g.dense_layers >= 0 && g.dense_layers < g.layers &&
                std::isfinite(g.eps) && g.eps > 0 && std::isfinite(g.theta) && g.theta > 1 &&
                std::isfinite(g.route_scale) && g.route_scale > 0 && std::isfinite(g.rope_factor) && g.rope_factor > 0,
                "invalid model geometry or scalar");
        for (int l = 0; l < g.layers; ++l) {
            require(integer(f, "attention.head_count", -1, l) == g.heads &&
                    integer(f, "attention.head_count_kv", -1, l) == g.kv_heads &&
                    integer(f, "attention.key_length", -1, l) == g.head_dim &&
                    integer(f, "attention.value_length", g.head_dim, l) == g.head_dim, "non-uniform attention geometry");
            const auto k = l < g.dense_layers ? "feed_forward_length" : "expert_feed_forward_length";
            const int d = integer(f, k, -1, l);
            require(d > 0 && d <= 65536, "invalid FFN width at layer " + std::to_string(l));
            g.ff.push_back(d);
        }
        return g;
    }
};

inline bool supported_type(uint32_t t) {
    switch (t) {
    case 0: case 1: case 2: case 6: case 7: case 8: case 11: case 12: case 13: case 14:
    case 20: case 23: case 30: return true;
    default: return false;
    }
}

struct Tensor {
    const uint8_t* data = nullptr;
    std::string name;
    uint32_t type = 0;
    int in = 0, out = 0, experts = 1;
    int be = 0, bb = 0;
    size_t row_bytes = 0;
    bool present() const { return data != nullptr; }
    size_t matrix_bytes() const { return row_bytes * static_cast<size_t>(out); }
    size_t bytes() const { return matrix_bytes() * static_cast<size_t>(experts); }
    const uint8_t* row(int r, int e = 0) const { return data + (static_cast<size_t>(e) * out + r) * row_bytes; }
    Tensor matrix(int e) const {
        require(e >= 0 && e < experts, "expert index outside tensor " + name);
        Tensor t = *this; t.data = row(0, e); t.experts = 1;
        return t;
    }
    Tensor rows(int begin, int count) const {
        require(experts == 1 && begin >= 0 && count > 0 && begin <= out - count, "invalid slice " + name);
        Tensor t = *this; t.data = row(begin); t.out = count;
        return t;
    }
};

inline Tensor tensor(const GgufModel& file, const std::string& name, const std::vector<uint64_t>& shape, bool optional = false) {
    size_t shard = 0;
    const auto* t = file.find(name, &shard);
    if (!t && optional) return {};
    require(t != nullptr, "missing tensor " + name);
    require(t->shape == shape, "unexpected shape of " + name);
    require(supported_type(t->type), "unsupported GGUF type " + std::to_string(t->type) + " in " + name);
    require(file.in_bounds(*t, shard), "invalid payload for " + name);
    Tensor v;
    v.data = file.shard(shard).tensor_data(*t); v.name = name; v.type = t->type;
    v.in = static_cast<int>(shape[0]); v.out = shape.size() > 1 ? static_cast<int>(shape[1]) : 1;
    v.experts = shape.size() > 2 ? static_cast<int>(shape[2]) : 1;
    require(block_geometry(v.type, v.be, v.bb) && v.in % v.be == 0, "invalid block geometry " + name);
    v.row_bytes = static_cast<size_t>(v.in / v.be) * v.bb;
    return v;
}

inline void decode_block(uint32_t t, const uint8_t* p, float* out) {
    switch (t) {
    case 0: dequantize_f32(p, out, 1); return;
    case 1: dequantize_f16(p, out, 1); return;
    case 2: dequantize_q4_0(p, out); return;
    case 6: dequantize_q5_0(p, out); return;
    case 7: dequantize_q5_1(p, out); return;
    case 8: dequantize_q8_0(p, out); return;
    case 11: dequantize_q3_K(p, out); return;
    case 12: dequantize_q4_K(p, out); return;
    case 13: dequantize_q5_K(p, out); return;
    case 14: dequantize_q6_K(p, out); return;
    case 20: dequantize_iq4_nl(p, out); return;
    case 23: dequantize_iq4_xs(p, out); return;
    case 30: dequantize_bf16(p, out, 1); return;
    default: throw std::runtime_error("unsupported quantization");
    }
}
inline Vec unpack(const Tensor& w, int r = 0) {
    Vec x(w.in);
    const auto* p = w.row(r);
    if (w.type == 0) dequantize_f32(p, x.data(), w.in);
    else if (w.type == 1) dequantize_f16(p, x.data(), w.in);
    else if (w.type == 30) dequantize_bf16(p, x.data(), w.in);
    else for (int j = 0; j < w.in; j += w.be, p += w.bb) decode_block(w.type, p, x.data() + j);
    return x;
}

struct Ffn {
    Tensor gate, up, down;
};
struct Layer {
    Vec attn_norm, ffn_norm, router_bias;
    Tensor q, k, v, gate, o, router;
    Ffn dense, shared, routed;
};

class Model {
public:
    GgufModel file;
    Geometry g;
    Tensor embd, output;
    Vec out_norm;
    std::vector<Layer> layer;
    std::vector<int> eos;
    explicit Model(const std::string& path) : file(GgufModel::open(path)), g(Geometry::read(file.meta())) {
        const uint64_t H = g.hidden, Q = g.qdim(), K = g.kvdim(), E = g.experts;
        embd = tensor(file, "token_embd.weight", {H, static_cast<uint64_t>(g.vocab)});
        output = tensor(file, "output.weight", {H, static_cast<uint64_t>(g.vocab)}, true);
        if (!output.present()) output = embd;
        out_norm = unpack(tensor(file, "output_norm.weight", {H}));
        // Refuse alternate rotary factors instead of silently running the wrong positional encoding.
        for (size_t s = 0; s < file.size(); ++s) for (const auto& t : file.shard(s).tensors()) {
            require(t.name.find("rope_freqs") == std::string::npos && t.name.find("rope_factors") == std::string::npos,
                    "explicit RoPE factors not implemented: " + t.name);
        }
        for (const char* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"}) {
            if (const auto* v = file.meta().get(key)) {
                require(v->is_num() && v->u < static_cast<uint64_t>(g.vocab), "invalid end token id");
                eos.push_back(static_cast<int>(v->u));
            }
        }
        // MiniCPM5 generation_config has both EOS and the chat turn terminator.
        // GGUF may only carry the former as an explicit metadata key.
        for (auto id : file.meta().vocab_end_ids()) {
            require(id < static_cast<uint64_t>(g.vocab), "invalid vocabulary end token id");
            eos.push_back(static_cast<int>(id));
        }
        std::sort(eos.begin(), eos.end()); eos.erase(std::unique(eos.begin(), eos.end()), eos.end());
        for (int l = 0; l < g.layers; ++l) {
            Layer w;
            const std::string p = "blk." + std::to_string(l) + ".";
            w.attn_norm = unpack(tensor(file, p + "attn_norm.weight", {H}));
            w.ffn_norm = unpack(tensor(file, p + "ffn_norm.weight", {H}));
            if (file.find(p + "attn_qkv.weight")) {
                auto qkv = tensor(file, p + "attn_qkv.weight", {H, Q + 2 * K});
                w.q = qkv.rows(0, static_cast<int>(Q));
                w.k = qkv.rows(static_cast<int>(Q), static_cast<int>(K));
                w.v = qkv.rows(static_cast<int>(Q + K), static_cast<int>(K));
            } else {
                w.q = tensor(file, p + "attn_q.weight", {H, Q});
                w.k = tensor(file, p + "attn_k.weight", {H, K});
                w.v = tensor(file, p + "attn_v.weight", {H, K});
            }
            w.gate = tensor(file, p + "attn_gate.weight", {H, Q});
            w.o = tensor(file, p + "attn_output.weight", {Q, H});
            for (const char* n : {"attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_qkv.bias", "attn_gate.bias", "attn_output.bias", "attn_q_norm.weight", "attn_k_norm.weight"})
                require(!file.find(p + n), "unsupported attention tensor " + p + n);
            const uint64_t F = g.ff[l];
            auto ffn = [&](const std::string& suffix, uint64_t width, bool routed) {
                auto sh = [&](uint64_t a, uint64_t b) {
                    std::vector<uint64_t> v{a,b}; if (routed) v.push_back(E); return v;
                };
                return Ffn{tensor(file, p + "ffn_gate" + suffix + ".weight", sh(H,width)),
                           tensor(file, p + "ffn_up" + suffix + ".weight", sh(H,width)),
                           tensor(file, p + "ffn_down" + suffix + ".weight", sh(width,H))};
            };
            if (l < g.dense_layers) w.dense = ffn("", F, false);
            else {
                w.router = tensor(file, p + "ffn_gate_inp.weight", {H, E});
                w.router_bias = unpack(tensor(file, p + "exp_probs_b.bias", {E}));
                w.routed = ffn("_exps", F, true);
                if (g.shared) w.shared = ffn("_shexp", F * static_cast<uint64_t>(g.shared), false);
            }
            layer.push_back(std::move(w));
        }
    }
    bool is_eos(int id) const { return std::find(eos.begin(), eos.end(), id) != eos.end(); }
};
} // namespace strata::minicpm5
