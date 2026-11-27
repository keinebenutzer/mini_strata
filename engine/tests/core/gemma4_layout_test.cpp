// tests/core/gemma4_layout_test.cpp - Gemma 4 (gemma4) on a synthetic GGUF: no model, no GPU.
//
//   * the architecture guard accepts gemma4 (and needs no ssm.* key - the family has no GDN layer) and reads its
//     per-layer arrays attention.head_count_kv / attention.sliding_window_pattern;
//   * read_gemma4_geometry gives the two head widths (full / sliding window), the per-layer KV heads and the
//     derived full-attention interval;
//   * the layout table accepts a complete file - including the full-attention layer that carries NO attn_v (V is
//     derived from K there) - and refuses a wrong shape, a missing tensor of a layer that must have one, and a
//     tensor the table does not name.
//
// The file is small on purpose: the table is derived from the metadata, so a 2-layer model with 256-wide
// embeddings exercises exactly the same code as the 30-layer 26B-A4B.
#include "gguf_fixture.hpp"

#include "strata/core/family_layout.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-gemma4-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

using fixture::Kv;
using fixture::Tensor;

// A tiny gemma4: 2 layers (0 = sliding window, 1 = full), 256-wide embeddings, 2 Q heads, KV heads 2 / 1, head
// width 32 / 64, 4 experts with top-2, the experts' FFN 32 (fused gate_up 64), the dense branch 64.
std::vector<Kv> meta_kv() {
    std::vector<std::string> vocab;
    for (int i = 0; i < 16; ++i) vocab.push_back("tok" + std::to_string(i));
    return {
        fixture::str("general.architecture", "gemma4"),
        fixture::str("general.name", "tiny-gemma4"),
        fixture::u32("gemma4.block_count", 2),
        fixture::u32("gemma4.embedding_length", 256),
        fixture::u32("gemma4.attention.head_count", 2),
        fixture::u32("gemma4.attention.head_count_kv", 0),   // replaced by the array below
        fixture::u32("gemma4.attention.key_length", 64),
        fixture::u32("gemma4.attention.value_length", 64),
        fixture::u32("gemma4.attention.key_length_swa", 32),
        fixture::u32("gemma4.attention.value_length_swa", 32),
        fixture::u32("gemma4.attention.sliding_window", 8),
        fixture::u32("gemma4.attention.shared_kv_layers", 0),
        fixture::u32("gemma4.expert_count", 4),
        fixture::u32("gemma4.expert_used_count", 2),
        fixture::u32("gemma4.expert_feed_forward_length", 32),
        fixture::u32("gemma4.feed_forward_length", 64),
        fixture::u32("gemma4.rope.dimension_count", 64),
        fixture::u32("gemma4.rope.dimension_count_swa", 32),
        fixture::f32("gemma4.rope.freq_base", 1000000.0f),
        fixture::f32("gemma4.rope.freq_base_swa", 10000.0f),
        fixture::f32("gemma4.final_logit_softcapping", 30.0f),
        fixture::f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f),
        fixture::u32("gemma4.embedding_length_per_layer_input", 0),
        fixture::str("tokenizer.ggml.model", "gemma4"),
        fixture::strs("tokenizer.ggml.tokens", vocab),
    };
}

/// The per-layer arrays as GGUF u32 arrays (the real file writes i32 / bool; the reader takes any numeric kind).
void add_layer_arrays(std::vector<Kv>& kv) {
    for (Kv& k : kv) {
        if (k.key == "gemma4.attention.head_count_kv") {
            k = fixture::u32s(k.key, {2, 1});
        } else if (k.key == "gemma4.attention.sliding_window_pattern") {
            k = fixture::u32s(k.key, {1, 0});
        }
    }
    kv.push_back(fixture::u32s("gemma4.attention.sliding_window_pattern", {1, 0}));
}

/// Every tensor of the tiny model.  `with_swa_v` / `with_full_v` decide the attn_v tensors (the full layer must
/// not have one), `extra` adds a tensor the table does not name.
std::vector<Tensor> tensors(bool with_swa_v = true, bool with_full_v = false, bool extra = false) {
    constexpr uint32_t F32 = 0, Q4_0 = 2, Q8_0 = 8, Q2_K = 10;
    std::vector<Tensor> t;
    auto layer = [&](int l, uint64_t hd, uint64_t nkv, bool v) {
        const std::string p = "blk." + std::to_string(l) + ".";
        t.push_back({p + "attn_q.weight", {256, 2 * hd}, Q4_0});
        t.push_back({p + "attn_k.weight", {256, nkv * hd}, Q4_0});
        if (v) t.push_back({p + "attn_v.weight", {256, nkv * hd}, Q4_0});
        t.push_back({p + "attn_output.weight", {2 * hd, 256}, Q4_0});
        t.push_back({p + "attn_q_norm.weight", {hd}, F32});
        t.push_back({p + "attn_k_norm.weight", {hd}, F32});
        t.push_back({p + "attn_norm.weight", {256}, F32});
        t.push_back({p + "post_attention_norm.weight", {256}, F32});
        t.push_back({p + "ffn_norm.weight", {256}, F32});
        t.push_back({p + "ffn_gate.weight", {256, 64}, Q2_K});
        t.push_back({p + "ffn_up.weight", {256, 64}, Q2_K});
        t.push_back({p + "ffn_down.weight", {64, 256}, Q4_0});
        t.push_back({p + "post_ffw_norm_1.weight", {256}, F32});
        t.push_back({p + "pre_ffw_norm_2.weight", {256}, F32});
        t.push_back({p + "ffn_gate_inp.weight", {256, 4}, F32});
        t.push_back({p + "ffn_gate_inp.scale", {256}, F32});
        t.push_back({p + "ffn_gate_up_exps.weight", {256, 64, 4}, Q2_K});
        t.push_back({p + "ffn_down_exps.weight", {32, 256, 4}, Q4_0});
        t.push_back({p + "ffn_down_exps.scale", {4}, F32});
        t.push_back({p + "post_ffw_norm_2.weight", {256}, F32});
        t.push_back({p + "post_ffw_norm.weight", {256}, F32});
        t.push_back({p + "layer_output_scale.weight", {1}, F32});
    };
    layer(0, 32, 2, with_swa_v);   // the sliding-window layer
    layer(1, 64, 1, with_full_v);  // the full-attention layer: no attn_v by design
    t.push_back({"token_embd.weight", {256, 16}, Q8_0});
    t.push_back({"output_norm.weight", {256}, F32});
    t.push_back({"rope_freqs.weight", {32}, F32});
    if (extra) t.push_back({"blk.0.attn_gate.weight", {256, 32}, Q4_0});
    return t;
}

}  // namespace

int main() {
    TempDir dir;
    std::vector<Kv> kv = meta_kv();
    add_layer_arrays(kv);

    // ---- the guard and the family ----
    const fs::path good = dir.path / "gemma4.gguf";
    fixture::write(good, kv, tensors());
    {
        strata::GgufFile f(good.string());
        check(strata::check_architecture(f).empty(), "the guard accepts a gemma4 file (and asks for no ssm.* key)");
        check(strata::model_family(f) == strata::ModelFamily::Gemma4, "general.architecture gemma4 -> ModelFamily::Gemma4");
        check(strata::model_family_from_arch("gemma4") == strata::ModelFamily::Gemma4, "model_family_from_arch(\"gemma4\")");
        check(std::string(strata::model_family_arch(strata::ModelFamily::Gemma4)) == "gemma4", "model_family_arch(Gemma4)");
        check(std::string(strata::model_family_title(strata::ModelFamily::Gemma4)) == "Gemma 4", "model_family_title(Gemma 4)");

        // ---- the geometry ----
        strata::core::Gemma4Geometry g;
        std::string err;
        check(strata::core::read_gemma4_geometry(f, g, err), "read_gemma4_geometry reads the file");
        if (!err.empty()) std::printf("    %s\n", err.c_str());
        check(g.n_layers == 2 && g.n_embd == 256 && g.n_vocab == 16 && g.n_head == 2, "layers / embedding / vocab / Q heads");
        check(g.head_dim_full == 64 && g.head_dim_swa == 32, "the two head widths (512 / 256 in the real model)");
        check(g.is_swa_layer(0) && !g.is_swa_layer(1), "sliding_window_pattern: layer 0 windowed, layer 1 full");
        check(g.n_head_kv(0) == 2 && g.n_head_kv(1) == 1, "head_count_kv per layer");
        check(g.head_dim(0) == 32 && g.head_dim(1) == 64, "head_dim(layer) follows the pattern");
        check(g.q_width(1) == 128 && g.kv_width(1) == 64, "q_width / kv_width of the full layer");
        check(g.n_rot(0) == 32 && g.n_rot(1) == 64, "rope.dimension_count per layer");
        check(g.rope_base(0) == 10000.0 && g.rope_base(1) == 1000000.0, "rope.freq_base per layer");
        check(g.n_expert == 4 && g.n_expert_used == 2 && g.n_ff_expert == 32 && g.n_ff_shared == 64,
              "experts, top-k, the experts' FFN and the dense branch's width");
        check(g.sliding_window == 8 && g.shared_kv_layers == 0 && g.ple_width == 0, "window, shared_kv_layers, PLE");
        check(g.softcap == 30.0, "final_logit_softcapping");
        check(g.full_interval == 2, "the full-attention interval, derived from the pattern");

        // ---- the layout table ----
        strata::GgufModel m = strata::GgufModel::open(good.string());
        size_t found = 0;
        err.clear();
        check(strata::core::check_gemma4_layout(m, g, err, &found), "the layout table accepts the complete file");
        if (!err.empty()) std::printf("    %s\n", err.c_str());
        check(found == 46, "46 tensors found (22 + 21 + 3: the full layer has no attn_v)");
        check(strata::core::gemma4_layer_tensors(g, 1).size() == 22, "the table still names attn_v for the full layer");
        bool v_optional = false;
        for (const strata::core::TensorWant& w : strata::core::gemma4_layer_tensors(g, 1))
            if (w.name == "attn_v.weight") v_optional = w.optional;
        check(v_optional, "and names it as optional there");
        bool v_required = false;
        for (const strata::core::TensorWant& w : strata::core::gemma4_layer_tensors(g, 0))
            if (w.name == "attn_v.weight") v_required = !w.optional;
        check(v_required, "while the windowed layer must carry one");

        // the fused gate_up tensor and the per-expert scales are named with the expert axis last
        bool fused = false, scales = false;
        for (const strata::core::TensorWant& w : strata::core::gemma4_layer_tensors(g, 0)) {
            if (w.name == "ffn_gate_up_exps.weight" && w.shape == std::vector<int64_t>{256, 64, 4}) fused = true;
            if (w.name == "ffn_down_exps.scale" && w.shape == std::vector<int64_t>{4}) scales = true;
        }
        check(fused, "ffn_gate_up_exps.weight is [n_embd, 2 * expert_ff, n_expert]");
        check(scales, "ffn_down_exps.scale is [n_expert]");
    }

    // ---- the refusals ----
    {
        const fs::path extra = dir.path / "gemma4-extra.gguf";
        fixture::write(extra, kv, tensors(true, false, true));
        strata::GgufModel m = strata::GgufModel::open(extra.string());
        strata::core::Gemma4Geometry g;
        std::string err;
        strata::core::read_gemma4_geometry(m.meta(), g, err);
        check(!strata::core::check_gemma4_layout(m, g, err), "a tensor the table does not name is refused");
        check(err.find("attn_gate") != std::string::npos, "and it is named: " + err);
    }
    {
        const fs::path nov = dir.path / "gemma4-no-swa-v.gguf";
        fixture::write(nov, kv, tensors(false, false, false));
        strata::GgufModel m = strata::GgufModel::open(nov.string());
        strata::core::Gemma4Geometry g;
        std::string err;
        strata::core::read_gemma4_geometry(m.meta(), g, err);
        check(!strata::core::check_gemma4_layout(m, g, err), "a windowed layer without attn_v is refused");
        check(err.find("blk.0.attn_v") != std::string::npos, "and it is named: " + err);
    }
    {
        const fs::path wrong = dir.path / "gemma4-wrong-shape.gguf";
        std::vector<Tensor> ts = tensors();
        for (Tensor& t : ts)
            if (t.name == "blk.0.attn_q.weight") t.shape[1] = 128;   // the windowed layer's Q is 2 * 32 wide
        fixture::write(wrong, kv, ts);
        strata::GgufModel m = strata::GgufModel::open(wrong.string());
        strata::core::Gemma4Geometry g;
        std::string err;
        strata::core::read_gemma4_geometry(m.meta(), g, err);
        check(!strata::core::check_gemma4_layout(m, g, err), "a wrong shape is refused");
        check(err.find("blk.0.attn_q.weight") != std::string::npos, "and it is named: " + err);
    }
    {
        // the guard: no sliding_window_pattern, no head_count_kv
        std::vector<Kv> bad = kv;
        for (auto it = bad.begin(); it != bad.end();)
            if (it->key == "gemma4.attention.sliding_window_pattern") it = bad.erase(it);
            else ++it;
        const fs::path p = dir.path / "gemma4-no-pattern.gguf";
        fixture::write(p, bad, tensors());
        strata::GgufFile f(p.string());
        check(!strata::check_architecture_gemma4(f).empty(), "the guard wants one value per layer");
    }

    std::printf("gemma4_layout_test: %d failure%s\n", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
