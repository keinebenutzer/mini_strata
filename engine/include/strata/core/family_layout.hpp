// include/strata/core/family_layout.hpp - per model family: the geometry read from a GGUF's metadata, and the
// tensor layout table (every tensor of a layer, by name and GGUF shape) checked against a model file's directory.
//
// Header-only and GPU-free: the engine, the tools and the unit tests (tests/core/model_family_test.cpp) share it.
//
//   * geometry_from_gguf: fills core::ModelGeometry from "<arch>.*" keys.  For qwen4exp the keys a file does not
//     carry keep Flash-Next's values (the struct defaults, which every published qwen4exp file matches); for
//     qwen35moe every key is required (check_architecture_qwen35moe).
//   * compiled_geometry_mismatch: the first field where a geometry differs from the shapes this engine's kernels
//     are built for (the expert count and top-k are run-time values and are not compared).
//   * layer_tensors / global_tensors: the layout tables.  Names are GGUF names (blk.N.<suffix>), shapes are in
//     GGUF order (dim 0 contiguous), as tools/gguf_reader.py prints them.
//   * check_gguf_layout: every table entry present with its shape, inside its file, of a type with a known block
//     size; and, for a family whose table is complete (qwen35moe), no blk.* tensor the table does not name.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_family.hpp"
#include "strata/core/geometry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace strata::core {

/// gemma4's geometry.  ModelGeometry cannot hold it: Gemma 4 has TWO head widths (512 on the full-attention
/// layers, 256 on the sliding-window ones) and a per-layer KV-head count, both read from
/// attention.sliding_window_pattern / attention.head_count_kv.  `is_swa[l]` is the file's bool array (true = the
/// layer attends inside `sliding_window`), `head_kv[l]` its KV heads.
struct Gemma4Geometry {
    int64_t n_embd = 0;             ///< embedding_length (2816)
    int64_t n_layers = 0;           ///< block_count (30)
    int64_t n_vocab = 0;            ///< tokenizer.ggml.tokens (262144); the lm head is tied to token_embd
    int64_t n_head = 0;             ///< attention.head_count (16)
    int64_t head_dim_full = 0;      ///< attention.key_length (512)
    int64_t head_dim_swa = 0;       ///< attention.key_length_swa (256)
    int64_t n_rot_full = 0;         ///< rope.dimension_count (512)
    int64_t n_rot_swa = 0;          ///< rope.dimension_count_swa (256)
    double rope_base_full = 0;      ///< rope.freq_base (1e6)
    double rope_base_swa = 0;       ///< rope.freq_base_swa (1e4)
    int64_t n_expert = 0;           ///< expert_count (128)
    int64_t n_expert_used = 0;      ///< expert_used_count (8)
    int64_t n_ff_expert = 0;        ///< expert_feed_forward_length (704); the fused gate_up tensor is 2 * 704 wide
    int64_t n_ff_shared = 0;        ///< feed_forward_length (2112): the dense branch, NOT the experts' width
    int64_t sliding_window = 0;     ///< attention.sliding_window (1024)
    int64_t shared_kv_layers = 0;   ///< attention.shared_kv_layers (0: every layer keeps its own KV)
    int64_t ple_width = 0;          ///< embedding_length_per_layer_input (0: the PLE branch is off)
    double rms_eps = 0;             ///< attention.layer_norm_rms_epsilon (1e-6)
    double softcap = 0;             ///< final_logit_softcapping (30: logits = 30 * tanh(x / 30))
    int64_t full_interval = 0;      ///< derived: the distance between full-attention layers (6), 0 when irregular
    std::vector<char> is_swa;       ///< [n_layers]
    std::vector<int64_t> head_kv;   ///< [n_layers]

    bool is_swa_layer(int64_t l) const { return l >= 0 && l < n_layers && is_swa[(size_t) l] != 0; }
    int64_t head_dim(int64_t l) const { return is_swa_layer(l) ? head_dim_swa : head_dim_full; }
    int64_t n_head_kv(int64_t l) const { return head_kv[(size_t) l]; }
    int64_t n_rot(int64_t l) const { return is_swa_layer(l) ? n_rot_swa : n_rot_full; }
    double rope_base(int64_t l) const { return is_swa_layer(l) ? rope_base_swa : rope_base_full; }
    /// The attention block's width: the Q projection is n_head * head_dim, K/V are n_head_kv(l) * head_dim.
    int64_t q_width(int64_t l) const { return n_head * head_dim(l); }
    int64_t kv_width(int64_t l) const { return n_head_kv(l) * head_dim(l); }
};

/// Fills `g` from gemma4's metadata keys.  `strata::check_architecture` has already run (geometry_from_gguf runs
/// it); this reads the values and derives the per-layer view.  False with `err` when a value is impossible.
inline bool read_gemma4_geometry(const strata::GgufFile& meta, Gemma4Geometry& g, std::string& err) {
    auto num = [&](const char* key, int64_t& dst) {
        if (const strata::MetaValue* v = meta.get(std::string("gemma4.") + key))
            if (v->is_num()) dst = (int64_t) v->u;
    };
    auto fnum = [&](const char* key, double& dst) {
        if (const strata::MetaValue* v = meta.get(std::string("gemma4.") + key))
            if (v->is_num()) dst = v->num();
    };
    g = Gemma4Geometry{};
    int64_t block_count = 0;
    num("block_count", block_count);
    num("embedding_length", g.n_embd);
    num("attention.head_count", g.n_head);
    num("attention.key_length", g.head_dim_full);
    num("attention.key_length_swa", g.head_dim_swa);
    num("rope.dimension_count", g.n_rot_full);
    num("rope.dimension_count_swa", g.n_rot_swa);
    fnum("rope.freq_base", g.rope_base_full);
    fnum("rope.freq_base_swa", g.rope_base_swa);
    num("expert_count", g.n_expert);
    num("expert_used_count", g.n_expert_used);
    num("expert_feed_forward_length", g.n_ff_expert);
    num("feed_forward_length", g.n_ff_shared);
    num("attention.sliding_window", g.sliding_window);
    num("attention.shared_kv_layers", g.shared_kv_layers);
    num("embedding_length_per_layer_input", g.ple_width);
    fnum("attention.layer_norm_rms_epsilon", g.rms_eps);
    fnum("final_logit_softcapping", g.softcap);
    if (const strata::MetaValue* v = meta.get("tokenizer.ggml.tokens"))
        if (v->type == strata::MetaType::ARRAY && v->count > 0) g.n_vocab = (int64_t) v->count;
    if (!strata::read_gemma4_layer_array(meta, "gemma4.attention.head_count_kv", block_count, g.head_kv, err))
        return false;
    std::vector<int64_t> pattern;
    if (!strata::read_gemma4_layer_array(meta, "gemma4.attention.sliding_window_pattern", block_count, pattern, err))
        return false;
    g.n_layers = block_count;
    g.is_swa.assign((size_t) block_count, 0);
    for (int64_t l = 0; l < block_count; ++l) g.is_swa[(size_t) l] = pattern[(size_t) l] ? 1 : 0;
    // the full-attention interval, derived from the pattern (Gemma 4 26B-A4B: full at 5, 11, 17, 23, 29 -> 6).
    // 0 when the full layers are not evenly spaced; nothing here depends on it, it is what a summary should say.
    for (int64_t l = 0; l < block_count; ++l) {
        if (g.is_swa_layer(l)) continue;
        const int64_t cand = l + 1;
        bool even = true;
        for (int64_t k = 0; k < block_count; ++k)
            if (g.is_swa_layer(k) != (k % cand != cand - 1)) { even = false; break; }
        if (even) { g.full_interval = cand; break; }
    }
    char buf[256];
    auto bad = [&](const char* what) {
        std::snprintf(buf, sizeof buf, "%s: %s", meta.path().c_str(), what);
        err = buf;
        return false;
    };
    if (g.n_layers <= 0 || g.n_embd <= 0 || g.n_head <= 0 || g.head_dim_full <= 0 || g.head_dim_swa <= 0 ||
        g.n_expert <= 0 || g.n_expert_used <= 0 || g.n_ff_expert <= 0 || g.sliding_window <= 0)
        return bad("a gemma4 geometry key is zero or out of range");
    if (g.n_vocab <= 0) return bad("tokenizer.ggml.tokens is missing, so the embedding's width is unknown");
    return true;
}

/// Fills `g` (and `top_k`, the experts per token) from the metadata shard `meta`.  False with `err` when the
/// architecture guard refuses the file or a key has an impossible value.
inline bool geometry_from_gguf(const strata::GgufFile& meta, ModelGeometry& g, int64_t& top_k, std::string& err) {
    err = strata::check_architecture(meta);
    if (!err.empty()) return false;
    const strata::ModelFamily family = strata::model_family(meta);
    const std::string p = std::string(strata::model_family_arch(family)) + ".";
    g = ModelGeometry{};
    g.family = family;
    if (family == strata::ModelFamily::Gemma4) {
        // gemma4's own geometry (two head widths, a per-layer KV-head count) lives in Gemma4Geometry; the shared
        // struct carries the full-attention layer's shape as the upper bound and the shared expert's width.
        Gemma4Geometry gg;
        if (!read_gemma4_geometry(meta, gg, err)) return false;
        top_k = gg.n_expert_used;
        g.n_embd = gg.n_embd;
        g.n_layers = gg.n_layers;
        g.n_vocab = gg.n_vocab;
        g.rms_eps = gg.rms_eps;
        g.n_head = gg.n_head;
        g.n_head_kv = gg.n_head_kv(0);
        for (int64_t l = 1; l < gg.n_layers; ++l) g.n_head_kv = std::min(g.n_head_kv, gg.n_head_kv(l));
        g.head_dim = gg.head_dim_full;
        g.n_rot = gg.n_rot_full;
        g.n_expert = gg.n_expert;
        g.n_expert_used = gg.n_expert_used;
        g.n_ff = gg.n_ff_expert;        // the routed experts' width (704)
        g.n_ff_shexp = gg.n_ff_shared;  // the dense branch's width (2112) - gemma4 decouples them
        g.qsa_interval = gg.full_interval ? gg.full_interval : 1;   // full attention every 6th layer
        g.hc = g.hc_lr = 0;             // no hyper connections
        g.idx_q_heads = g.idx_key_dim = 0;
        g.n_mtp_layers = 0;             // no nextn block in a gemma4 file
        // GDN's fields stay at their defaults: gemma4 has no linear-attention layer and nothing reads them here.
        return true;
    }
    // a key the file carries replaces the default; `required` keys were checked present by the guard
    auto num = [&](const char* key, int64_t& dst) {
        if (const strata::MetaValue* v = meta.get(p + key))
            if (v->is_num()) dst = (int64_t) v->u;
    };
    int64_t block_count = g.n_layers, key_length = g.head_dim, value_length = -1;
    num("block_count", block_count);
    num("embedding_length", g.n_embd);
    num("attention.head_count", g.n_head);
    num("attention.head_count_kv", g.n_head_kv);
    num("attention.key_length", key_length);
    num("attention.value_length", value_length);
    num("expert_count", g.n_expert);
    top_k = 10;
    num("expert_used_count", top_k);
    g.n_expert_used = top_k;
    num("expert_feed_forward_length", g.n_ff);
    num("expert_shared_feed_forward_length", g.n_ff_shexp);
    num("ssm.conv_kernel", g.ssm_d_conv);
    num("ssm.state_size", g.ssm_state_size);
    num("ssm.group_count", g.ssm_k_heads);
    num("ssm.time_step_rank", g.ssm_v_heads);
    num("ssm.inner_size", g.ssm_value_dim);
    num("full_attention_interval", g.qsa_interval);
    g.head_dim = key_length;
    if (family == strata::ModelFamily::Qwen35Moe) {
        num("nextn_predict_layers", g.n_mtp_layers);
        // #6522: Ollama/llama.cpp GGUFs may encode attention.head_count_kv (and head_count) as a per-layer array
        // (e.g. [0,0,0,2] x 10); resolve via the shared helper so we never fall back to entry 0 or defaults.
        std::string per_err = strata::read_qwen35moe_layer_int(meta, "qwen35moe.attention.head_count", block_count,
                                                               g.n_mtp_layers, g.qsa_interval, g.n_head);
        if (!per_err.empty()) { err = per_err; return false; }
        per_err = strata::read_qwen35moe_layer_int(meta, "qwen35moe.attention.head_count_kv", block_count,
                                                  g.n_mtp_layers, g.qsa_interval, g.n_head_kv);
        if (!per_err.empty()) { err = per_err; return false; }
        g.hc = g.hc_lr = 0;                 // a plain pre-norm residual
        g.idx_q_heads = g.idx_key_dim = 0;  // dense attention, no sparse indexer
    } else {
        num("hyper_connection.count", g.hc);
        num("hyper_connection.low_rank", g.hc_lr);
        num("attention.indexer.head_count", g.idx_q_heads);
        num("attention.indexer.key_length", g.idx_key_dim);
    }
    g.n_layers = block_count - g.n_mtp_layers;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    if (const strata::MetaValue* v = meta.get("tokenizer.ggml.tokens"))
        if (v->type == strata::MetaType::ARRAY && v->count > 0) g.n_vocab = (int64_t) v->count;

    char buf[256];
    auto bad = [&](const char* what) {
        std::snprintf(buf, sizeof buf, "%s: %s", meta.path().c_str(), what);
        err = buf;
        return false;
    };
    if (g.n_layers <= 0 || g.n_embd <= 0 || g.n_head <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0 || g.n_expert <= 0 ||
        top_k <= 0 || top_k > g.n_expert || g.n_ff <= 0 || g.ssm_state_size <= 0 || g.ssm_k_heads <= 0 ||
        g.ssm_v_heads <= 0 || g.ssm_d_conv <= 0 || g.qsa_interval < 2)
        return bad("a geometry key is zero or out of range");
    if (value_length >= 0 && value_length != key_length) return bad("attention.key_length != attention.value_length");
    if (g.ssm_value_dim != g.ssm_state_size * g.ssm_v_heads) return bad("ssm.inner_size != ssm.state_size * ssm.time_step_rank");
    if (g.ssm_v_heads % g.ssm_k_heads) return bad("ssm.time_step_rank is not a multiple of ssm.group_count");
    if (g.n_head % g.n_head_kv) return bad("attention.head_count is not a multiple of attention.head_count_kv");
    if (g.n_layers % g.qsa_interval) return bad("the layer count is not a multiple of full_attention_interval");
    return true;
}

/// The first geometry field that differs from the shapes this engine's kernels are built for (ModelGeometry's
/// defaults, Flash-Next's), as "<what> is <got>, this engine's kernels are built for <want>"; empty when none.
/// n_expert and top-k are run-time sizes (the Coder ships 256 experts) and n_vocab is the embedding's business.
inline std::string compiled_geometry_mismatch(const ModelGeometry& g) {
    const ModelGeometry& c = kCompiledGeometry;
    if (g.family != c.family)
        return std::string("the model is ") + strata::model_family_title(g.family) + ", this engine's kernels are built "
               "for " + strata::model_family_title(c.family);
    struct F {
        const char* what;
        int64_t got, want;
    };
    const F fields[] = {
        {"embedding_length", g.n_embd, c.n_embd},
        {"the layer count", g.n_layers, c.n_layers},
        {"full_attention_interval", g.qsa_interval, c.qsa_interval},
        {"ssm.state_size", g.ssm_state_size, c.ssm_state_size},
        {"ssm.group_count", g.ssm_k_heads, c.ssm_k_heads},
        {"ssm.time_step_rank", g.ssm_v_heads, c.ssm_v_heads},
        {"ssm.conv_kernel", g.ssm_d_conv, c.ssm_d_conv},
        {"the GDN conv channels", g.ssm_conv_channels, c.ssm_conv_channels},
        {"ssm.inner_size", g.ssm_value_dim, c.ssm_value_dim},
        {"attention.head_count", g.n_head, c.n_head},
        {"attention.head_count_kv", g.n_head_kv, c.n_head_kv},
        {"attention.key_length", g.head_dim, c.head_dim},
        {"attention.indexer.head_count", g.idx_q_heads, c.idx_q_heads},
        {"attention.indexer.key_length", g.idx_key_dim, c.idx_key_dim},
        {"hyper_connection.count", g.hc, c.hc},
        {"hyper_connection.low_rank", g.hc_lr, c.hc_lr},
        {"expert_feed_forward_length", g.n_ff, c.n_ff},
        {"expert_shared_feed_forward_length", g.n_ff_shexp, c.n_ff_shexp},
        {"the in-file MTP layers", g.n_mtp_layers, c.n_mtp_layers},
    };
    for (const F& f : fields)
        if (f.got != f.want) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "%s is %lld, this engine's kernels are built for %lld", f.what,
                          (long long) f.got, (long long) f.want);
            return buf;
        }
    return {};
}

enum class LayerKind { Gdn, Attention, Mtp };

inline LayerKind layer_kind(const ModelGeometry& g, int64_t layer) {
    if (layer >= g.n_layers) return LayerKind::Mtp;
    return is_qsa_layer(g, layer) ? LayerKind::Attention : LayerKind::Gdn;
}

/// One tensor of the layout table: its name (a blk.N. suffix for a layer's, the full name for a global one) and
/// its GGUF shape.  `optional` entries may be absent from the file (gemma4's full-attention layers carry no attn_v).
struct TensorWant {
    std::string name;
    std::vector<int64_t> shape;
    bool optional = false;
};

/// Every tensor of layer `layer` (kind from `layer_kind`), by family.
inline std::vector<TensorWant> layer_tensors(const ModelGeometry& g, int64_t layer) {
    const LayerKind kind = layer_kind(g, layer);
    const int64_t N = g.n_embd, NE = g.n_expert, FF = g.n_ff, FS = g.n_ff_shexp;
    std::vector<TensorWant> t;
    auto add = [&](const char* s, std::vector<int64_t> shape) { t.push_back({s, std::move(shape)}); };
    // MoE, every layer (the MTP block's too)
    add("ffn_gate_inp.weight", {N, NE});
    add("ffn_gate_inp_shexp.weight", {N});
    add("ffn_gate_shexp.weight", {N, FS});
    add("ffn_up_shexp.weight", {N, FS});
    add("ffn_down_shexp.weight", {FS, N});
    add("ffn_gate_exps.weight", {N, FF, NE});
    add("ffn_up_exps.weight", {N, FF, NE});
    add("ffn_down_exps.weight", {FF, N, NE});
    if (g.has_hyper_connections()) {
        // gated residual (Flash-Next): `gr_read` transposes, so the file's orientation is [hc_dim, hc_lr] / [hc_lr, hc_dim]
        const int64_t H = g.hc_dim();
        add("hc_attn_down.weight", {H, g.hc_lr});
        add("hc_attn_up.weight", {g.hc_lr, H});
        add("hc_attn_inject.weight", {H, g.hc});
        add("hc_attn_norm.weight", {H});
        add("hc_ffn_down.weight", {H, g.hc_lr});
        add("hc_ffn_up.weight", {g.hc_lr, H});
        add("hc_ffn_inject.weight", {H, g.hc});
        add("hc_ffn_norm.weight", {H});
    } else {
        // plain pre-norm residual (qwen35moe): x += mixer(rms(x)); x += moe(rms(x))
        add("attn_norm.weight", {N});
        add("post_attention_norm.weight", {N});
    }
    if (kind == LayerKind::Gdn) {
        add("attn_qkv.weight", {N, g.ssm_conv_channels});
        add("attn_gate.weight", {N, g.ssm_value_dim});
        add("ssm_out.weight", {g.ssm_value_dim, N});
        add("ssm_conv1d.weight", {g.ssm_d_conv, g.ssm_conv_channels});
        add("ssm_alpha.weight", {N, g.ssm_v_heads});
        add("ssm_beta.weight", {N, g.ssm_v_heads});
        add("ssm_a", {g.ssm_v_heads});
        add("ssm_dt.bias", {g.ssm_v_heads});
        add("ssm_norm.weight", {g.ssm_state_size});
    } else {
        // attention (query + output gate in attn_q), also the MTP block's
        add("attn_q.weight", {N, 2 * g.n_head * g.head_dim});
        add("attn_k.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_v.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_output.weight", {g.n_head * g.head_dim, N});
        add("attn_q_norm.weight", {g.head_dim});
        add("attn_k_norm.weight", {g.head_dim});
        if (g.has_indexer() && kind == LayerKind::Attention) {
            // `q_proj` is the QUERY count, `k_proj` the KEY width (round 194: they are different numbers)
            add("indexer.q_proj.weight", {N, g.idx_q_heads * g.idx_key_dim});
            add("indexer.k_proj.weight", {N, g.idx_key_dim});
            add("indexer.q_norm.weight", {g.idx_key_dim});
            add("indexer.k_norm.weight", {g.idx_key_dim});
        }
    }
    if (kind == LayerKind::Mtp) {
        // the GGUF-native MTP block: eh_proj over concat(enorm(embedding), hnorm(hidden))
        add("nextn.eh_proj.weight", {2 * N, N});
        add("nextn.enorm.weight", {N});
        add("nextn.hnorm.weight", {N});
        add("nextn.shared_head_norm.weight", {N});
    }
    return t;
}

/// gemma4's tensors of layer `layer` (Gemma 4 26B-A4B and its siblings).  The shapes follow the layer's kind:
/// a sliding-window layer has head_dim 256 and 8 KV heads, a full-attention layer 512 and 2 - and the full
/// layers carry NO attn_v: llama.cpp's gemma4 derives V from K (V = RMSNorm(K)), so attn_v is optional there.
/// The routed experts are one fused gate_up tensor (704 gate columns, then 704 up columns) with a per-expert
/// `.scale`, and the dense branch has its own width (2112), not the experts' 704.
inline std::vector<TensorWant> gemma4_layer_tensors(const Gemma4Geometry& g, int64_t layer) {
    const bool swa = g.is_swa_layer(layer);
    const int64_t N = g.n_embd, NE = g.n_expert, FFe = g.n_ff_expert, FFs = g.n_ff_shared;
    const int64_t hd = swa ? g.head_dim_swa : g.head_dim_full;
    const int64_t nkv = g.n_head_kv(layer);
    std::vector<TensorWant> t;
    auto add = [&](const char* s, std::vector<int64_t> shape, bool optional = false) {
        t.push_back({s, std::move(shape), optional});
    };
    // attention (post-norm residual, Q/K per-head RMS-normed, no 1/sqrt(head_dim) scaling)
    add("attn_q.weight", {N, g.n_head * hd});
    add("attn_k.weight", {N, nkv * hd});
    add("attn_v.weight", {N, nkv * hd}, !swa);
    add("attn_output.weight", {g.n_head * hd, N});
    add("attn_q_norm.weight", {hd});
    add("attn_k_norm.weight", {hd});
    add("attn_norm.weight", {N});
    add("post_attention_norm.weight", {N});
    // the dense branch, run in parallel with the routed experts (GELU-tanh GLU = geglu)
    add("ffn_norm.weight", {N});
    add("ffn_gate.weight", {N, FFs});
    add("ffn_up.weight", {N, FFs});
    add("ffn_down.weight", {FFs, N});
    add("post_ffw_norm_1.weight", {N});
    // the routed branch: the router reads the attention output, softmax over the experts, top-8
    add("pre_ffw_norm_2.weight", {N});
    add("ffn_gate_inp.weight", {N, NE});
    add("ffn_gate_inp.scale", {N});
    add("ffn_gate_up_exps.weight", {N, 2 * FFe, NE});   // gate 0..703, up 704..1407; expert axis dim 2
    add("ffn_down_exps.weight", {FFe, N, NE});
    add("ffn_down_exps.scale", {NE});
    add("post_ffw_norm_2.weight", {N});
    add("post_ffw_norm.weight", {N});
    // per-layer residual scaling (HF's layer_scalar)
    add("layer_output_scale.weight", {1});
    return t;
}

/// The tensors outside gemma4's layers.  There is no output.weight: the lm head is tied to the embedding, and no
/// nextn block: Gemma 4's MTP drafter is a separate `gemma4-assistant` model.
inline std::vector<TensorWant> gemma4_global_tensors(const Gemma4Geometry& g) {
    std::vector<TensorWant> t;
    t.push_back({"token_embd.weight", {g.n_embd, g.n_vocab}});
    t.push_back({"output_norm.weight", {g.n_embd}});
    t.push_back({"rope_freqs.weight", {g.head_dim_full / 2}});   // the full layer's RoPE table (half-width pairs)
    return t;
}

/// The tensors outside the layers, by family.  (Flash-Next's output_norm, PLE and n-gram tables are not listed:
/// the published files place them differently, and their loaders check them.)
inline std::vector<TensorWant> global_tensors(const ModelGeometry& g) {
    std::vector<TensorWant> t;
    t.push_back({"token_embd.weight", {g.n_embd, g.n_vocab}});
    t.push_back({"output.weight", {g.n_embd, g.n_vocab}});
    if (g.has_hyper_connections()) {
        t.push_back({"output_hc_down.weight", {g.hc_dim(), g.hc_lr}});
        t.push_back({"output_hc_up.weight", {g.hc_lr, g.hc_dim()}});
        t.push_back({"output_hc_norm.weight", {g.hc_dim()}});
    } else {
        t.push_back({"output_norm.weight", {g.n_embd}});
    }
    return t;
}

/// Whether the family's table names every blk.* tensor its files carry (then an unnamed one is an error).
inline bool layout_table_complete(const ModelGeometry& g) {
    return g.family == strata::ModelFamily::Qwen35Moe || g.family == strata::ModelFamily::Gemma4;
}

/// Checks the model `m` against gemma4's layout table (`gg` from read_gemma4_geometry).  `checked` counts the
/// tensors found.  The table is complete, so a blk.* tensor it does not name is an error too.
inline bool check_gemma4_layout(const strata::GgufModel& m, const Gemma4Geometry& gg, std::string& err,
                                size_t* checked = nullptr) {
    std::set<std::string> named;
    size_t n = 0;
    auto check = [&](const std::string& name, const TensorWant& w) {
        named.insert(name);
        size_t s = 0;
        const strata::TensorInfo* t = m.find(name, &s);
        if (!t) {
            if (w.optional) return true;   // a full-attention layer carries no attn_v by design
            err = "missing " + name;
            return false;
        }
        bool same = t->shape.size() == w.shape.size();
        for (size_t i = 0; same && i < w.shape.size(); ++i) same = t->shape[i] == (uint64_t) w.shape[i];
        if (!same) {
            std::string got, want;
            for (uint64_t d : t->shape) got += (got.empty() ? "" : ", ") + std::to_string(d);
            for (int64_t d : w.shape) want += (want.empty() ? "" : ", ") + std::to_string(d);
            err = name + " is [" + got + "], the Gemma 4 layout wants [" + want + "]";
            return false;
        }
        if (!m.in_bounds(*t, s)) {
            err = name + " (" + t->type_name() + ") has no known size inside " + m.shard(s).path();
            return false;
        }
        ++n;
        return true;
    };
    for (const TensorWant& w : gemma4_global_tensors(gg))
        if (!check(w.name, w)) return false;
    for (int64_t l = 0; l < gg.n_layers; ++l)
        for (const TensorWant& w : gemma4_layer_tensors(gg, l))
            if (!check("blk." + std::to_string(l) + "." + w.name, w)) return false;
    for (size_t s = 0; s < m.size(); ++s)
        for (const strata::TensorInfo& t : m.shard(s).tensors())
            if (!named.count(t.name)) {
                err = t.name + " is not in the Gemma 4 layout";
                return false;
            }
    if (checked) *checked = n;
    return true;
}

/// Checks the model `m` (all shards) against the layout table of `g`.  `checked` counts the tensors found.
inline bool check_gguf_layout(const strata::GgufModel& m, const ModelGeometry& g, std::string& err,
                              size_t* checked = nullptr) {
    if (g.family == strata::ModelFamily::Gemma4) {   // its own table: two head widths, an optional attn_v
        Gemma4Geometry gg;
        if (!read_gemma4_geometry(m.shard(0), gg, err)) return false;
        return check_gemma4_layout(m, gg, err, checked);
    }
    std::set<std::string> named;
    size_t n = 0;
    auto check = [&](const std::string& name, const std::vector<int64_t>& shape) {
        named.insert(name);
        size_t s = 0;
        const strata::TensorInfo* t = m.find(name, &s);
        if (!t) {
            err = "missing " + name;
            return false;
        }
        bool same = t->shape.size() == shape.size();
        for (size_t i = 0; same && i < shape.size(); ++i) same = t->shape[i] == (uint64_t) shape[i];
        if (!same) {
            std::string got, want;
            for (uint64_t d : t->shape) got += (got.empty() ? "" : ", ") + std::to_string(d);
            for (int64_t d : shape) want += (want.empty() ? "" : ", ") + std::to_string(d);
            err = name + " is [" + got + "], the " + strata::model_family_title(g.family) + " layout wants [" + want + "]";
            return false;
        }
        if (!m.in_bounds(*t, s)) {
            err = name + " (" + t->type_name() + ") has no known size inside " + m.shard(s).path();
            return false;
        }
        ++n;
        return true;
    };
    for (const TensorWant& w : global_tensors(g))
        if (!check(w.name, w.shape)) return false;
    for (int64_t l = 0; l < g.n_layers + g.n_mtp_layers; ++l)
        for (const TensorWant& w : layer_tensors(g, l))
            if (!check("blk." + std::to_string(l) + "." + w.name, w.shape)) return false;
    if (layout_table_complete(g)) {
        for (size_t s = 0; s < m.size(); ++s)
            for (const strata::TensorInfo& t : m.shard(s).tensors())
                if (!named.count(t.name)) {
                    err = t.name + " is not in the " + std::string(strata::model_family_title(g.family)) + " layout";
                    return false;
                }
    }
    if (checked) *checked = n;
    return true;
}

}  // namespace strata::core
