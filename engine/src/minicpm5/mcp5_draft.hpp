// MiniCPM5 full-vocabulary anchor-first DSpark variant. Native GGUF weights.
#pragma once
#include "mcp5_batch.hpp"

namespace strata::minicpm5 {
inline double draft_number(const GgufFile& f, const std::string& k, double fallback = -1) {
    const auto* v = f.get("dflash." + k);
    if (!v) { require(fallback >= 0, "missing dflash." + k); return fallback; }
    require(v->is_num() && std::isfinite(v->num()), "invalid dflash." + k); return v->num();
}
inline int draft_integer(const GgufFile& f, const std::string& k, int fallback = -1) {
    double n = draft_number(f, k, fallback); require(n >= 0 && n <= 1048576 && std::floor(n) == n, "invalid dflash integer " + k); return int(n);
}
struct DraftLayer {
    Tensor q, k, v, o; Vec q_norm, k_norm, attn_norm, ffn_norm; Ffn ffn;
};
class DraftModel {
public:
    GgufModel file; Geometry g; int block = 0, mask = -1, rank = 0;
    std::vector<int> taps; Tensor fc, markov1, markov2, conf; Vec enc_norm, out_norm; float conf_bias = 0;
    std::vector<DraftLayer> layer;
    explicit DraftModel(const std::string& path, const Model& target) : file(GgufModel::open(path)) {
        const auto& f = file.meta(); const auto* arch = f.get("general.architecture");
        require(arch && arch->type == MetaType::STRING && arch->s == "dflash", "expected dflash GGUF for MiniCPM5 DSpark");
        require(draft_integer(f, "sample_from_anchor", 1) == 1 && draft_integer(f, "has_markov_context", 0) == 0,
                "only full-vocabulary anchor-first DSpark without recurrent context is supported");
        g.hidden = draft_integer(f, "embedding_length"); g.layers = draft_integer(f, "block_count");
        g.heads = draft_integer(f, "attention.head_count"); g.kv_heads = draft_integer(f, "attention.head_count_kv");
        g.head_dim = draft_integer(f, "attention.key_length"); g.rotary = draft_integer(f, "rope.dimension_count", g.head_dim);
        g.ctx = draft_integer(f, "context_length"); g.vocab = target.g.vocab;
        g.theta = float(draft_number(f, "rope.freq_base")); g.eps = float(draft_number(f, "attention.layer_norm_rms_epsilon"));
        block = draft_integer(f, "block_size");
        const int F = draft_integer(f, "feed_forward_length");
        require(g.hidden == target.g.hidden && g.layers > 0 && g.layers <= 32 && g.heads > 0 && g.heads <= 256 &&
                g.kv_heads > 0 && g.heads % g.kv_heads == 0 && g.head_dim > 0 && g.head_dim <= 1024 &&
                g.head_dim == draft_integer(f, "attention.value_length", g.head_dim) &&
                g.rotary > 0 && g.rotary <= g.head_dim && g.rotary % 2 == 0 && g.ctx > 0 &&
                block > 0 && block <= 8 && F > 0 && F <= 65536 && std::isfinite(g.theta) && g.theta > 1 &&
                std::isfinite(g.eps) && g.eps > 0, "invalid draft geometry");
        const auto* vocab = f.get("tokenizer.ggml.tokens");
        if (vocab) {
            require(vocab->type == MetaType::ARRAY && vocab->count == uint64_t(g.vocab), "draft vocabulary size mismatch");
            // GGUF reader retains only a prefix of string arrays. Check that prefix,
            // but do not claim a full token-by-token vocabulary identity check.
            const auto* tv = target.file.meta().get("tokenizer.ggml.tokens");
            if (tv) {
                require(tv->count == vocab->count && tv->items.size() == vocab->items.size(), "target vocabulary metadata mismatch");
                for (size_t i = 0; i < vocab->items.size(); ++i) require(tv->items[i].s == vocab->items[i].s, "draft vocabulary prefix mismatch");
            }
        }
        const auto* mt = f.get("tokenizer.ggml.mask_token_id");
        require(mt && mt->is_num() && mt->u < uint64_t(g.vocab), "invalid draft mask token"); mask = int(mt->u);
        const auto* target_layers = f.get("dflash.target_layers");
        require(target_layers && target_layers->type == MetaType::ARRAY && !target_layers->items.empty() &&
                target_layers->items.size() == target_layers->count && target_layers->count <= uint64_t(target.g.layers), "invalid draft target layers");
        for (const auto& v : target_layers->items) {
            require(v.is_num() && v.u < uint64_t(target.g.layers), "draft target tap out of range");
            const int l = int(v.u); require(std::find(taps.begin(), taps.end(), l) == taps.end(), "duplicate target tap"); taps.push_back(l);
        }
        const uint64_t H = g.hidden, Q = g.qdim(), K = g.kvdim(), V = g.vocab, FF = F;
        // Refuse variants with distinct embeddings, vocabulary maps, conv/selector
        // or per-layer context mixing rather than silently ignore their semantics.
        for (size_t s = 0; s < file.size(); ++s) for (const auto& t : file.shard(s).tensors()) {
            const auto& n = t.name;
            require(n != "token_embd.weight" && n != "output.weight" && n != "d2t" && n.find("ctx_mix") == std::string::npos &&
                    n.find("selector") == std::string::npos && n.find("conv_") == std::string::npos && n.find("rope_freqs") == std::string::npos &&
                    n.find("markov_ctx") == std::string::npos && n.find("attn_post_norm") == std::string::npos && n.find("ffn_post_norm") == std::string::npos &&
                    n.find("attn_sinks") == std::string::npos && n.find("out_scale") == std::string::npos && n.find("tok_norm") == std::string::npos &&
                    n != "markov_w2.scale", "unsupported draft variant tensor " + n);
        }
        fc = tensor(file, "fc.weight", {H*taps.size(), H}); enc_norm = unpack(tensor(file, "enc.output_norm.weight", {H}));
        out_norm = unpack(tensor(file, "output_norm.weight", {H}));
        const auto* w = file.find("markov_w1.weight");
        require(w && w->shape.size() == 2 && w->shape[0] > 0 && w->shape[0] <= 65536 && w->shape[1] == V, "invalid Markov rank"); rank = int(w->shape[0]);
        markov1 = tensor(file, "markov_w1.weight", {uint64_t(rank),V}); markov2 = tensor(file, "markov_w2.weight", {uint64_t(rank),V});
        if (file.find("conf_proj.weight")) {
            const auto* c = file.find("conf_proj.weight");
            const std::vector<uint64_t> shape = c->shape.size() == 1 ? std::vector<uint64_t>{H+uint64_t(rank)} : std::vector<uint64_t>{H+uint64_t(rank),1};
            conf = tensor(file, "conf_proj.weight", shape);
            if (file.find("conf_proj.bias")) conf_bias = unpack(tensor(file, "conf_proj.bias", {1}))[0];
        }
        require(!draft_integer(f, "has_confidence_head", 0) || conf.present(), "declared confidence head missing");
        for (int l = 0; l < g.layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + "."; DraftLayer a;
            a.attn_norm = unpack(tensor(file, p+"attn_norm.weight", {H})); a.ffn_norm = unpack(tensor(file, p+"ffn_norm.weight", {H}));
            a.q_norm = unpack(tensor(file, p+"attn_q_norm.weight", {uint64_t(g.head_dim)})); a.k_norm = unpack(tensor(file, p+"attn_k_norm.weight", {uint64_t(g.head_dim)}));
            a.q = tensor(file,p+"attn_q.weight", {H,Q}); a.k = tensor(file,p+"attn_k.weight", {H,K}); a.v = tensor(file,p+"attn_v.weight", {H,K});
            a.o = tensor(file,p+"attn_output.weight", {Q,H});
            a.ffn = Ffn{tensor(file,p+"ffn_gate.weight", {H,FF}), tensor(file,p+"ffn_up.weight", {H,FF}), tensor(file,p+"ffn_down.weight", {FF,H})};
            layer.push_back(std::move(a));
        }
    }
};

class DraftSession {
public:
    DraftSession(const DraftModel& m, const Model& target, BatchMatvec& mv, Cache& cache)
        : m_(m), target_(target), mv_(mv), cache_(cache) {
        require(cache.g.hidden == m.g.hidden && cache.g.layers == m.g.layers && cache.g.kvdim() == m.g.kvdim(), "draft cache mismatch");
    }
    int pos() const { return pos_; }
    void rollback(int keep) { require(keep >= 0 && keep <= pos_, "invalid draft rollback"); pos_ = keep; }
    void inject(const Batch& features) {
        require(!features.empty() && features.size() <= 8 && size_t(pos_) + features.size() <= size_t(cache_.capacity), "draft injection context overflow");
        const auto& g = m_.g;
        Batch fused = norm_batch(mv_.mul_batch(m_.fc, features), m_.enc_norm, g.eps);
        for (int l = 0; l < g.layers; ++l) {
            const auto& w = m_.layer[l];
            auto projected=mv_.project({w.k,w.v},fused);
            Batch k=std::move(projected[0]), v=std::move(projected[1]);
            for (size_t i = 0; i < k.size(); ++i) {
                head_norm(k[i], w.k_norm, g.eps);
                rotary(k[i], g.kv_heads, g.head_dim, g.rotary, pos_+int(i), g.theta, g.rope_factor);
            }
            cache_.write(l, pos_, k, v);
        }
        pos_ += int(features.size());
    }
    std::vector<int> propose(int anchor, int count, float p_min) {
        const auto& g = m_.g;
        require(anchor >= 0 && anchor < g.vocab && count > 0 && count <= m_.block && pos_+count <= cache_.capacity,
                "invalid DSpark proposal geometry");
        require(p_min >= 0 && p_min <= 1 && (p_min == 0 || m_.conf.present()), "invalid confidence threshold");
        Batch h(size_t(count), unpack(target_.embd, m_.mask)); h[0] = unpack(target_.embd, anchor);
        // Noise rows share bidirectional attention to the current block and the
        // committed prefix. They never increase pos_ or enter the committed cache.
        for (int l = 0; l < g.layers; ++l) {
            const auto& w = m_.layer[l]; Batch x = norm_batch(h, w.attn_norm, g.eps);
            auto projected=mv_.project({w.q,w.k,w.v},x);
            Batch q=std::move(projected[0]), k=std::move(projected[1]), v=std::move(projected[2]);
            for (int i = 0; i < count; ++i) {
                head_norm(q[i], w.q_norm, g.eps); head_norm(k[i], w.k_norm, g.eps);
                rotary(q[i], g.heads, g.head_dim, g.rotary, pos_+i, g.theta, g.rope_factor);
                rotary(k[i], g.kv_heads, g.head_dim, g.rotary, pos_+i, g.theta, g.rope_factor);
            }
            cache_.write(l, pos_, k, v);
            add_batch(h, mv_.mul_batch(w.o, cache_.attend(l, pos_, q, true)));
            add_batch(h, ffn_batch(mv_, w.ffn, norm_batch(h, w.ffn_norm, g.eps)));
        }
        h = norm_batch(h, m_.out_norm, g.eps);
        const bool device_logits=mv_.draft_begin_logits(target_.output,h);
        Batch logits;if(!device_logits)logits=mv_.mul_batch(target_.output,h);
        std::vector<int> result; int prev = anchor;
        for (int i = 0; i < count; ++i) {
            Vec context = unpack(m_.markov1, prev);
            if (p_min > 0) {
                Vec conf_input = h[i]; conf_input.insert(conf_input.end(), context.begin(), context.end());
                const float p = sigmoid(mv_.mul(m_.conf, conf_input)[0] + m_.conf_bias);
                require(std::isfinite(p), "non-finite draft confidence");
                if (p < p_min) break;
            }
            if(device_logits)prev=mv_.draft_pick(m_.markov2,context,i,g.vocab);
            else {add(logits[i],mv_.mul(m_.markov2,context));prev=argmax(logits[i]);}
            result.push_back(prev);
            if (target_.is_eos(prev)) break;
        }
        return result;
    }
private:
    const DraftModel& m_; const Model& target_; BatchMatvec& mv_; Cache& cache_; int pos_ = 0;
};

// Always use the target's greedy decisions. On rejection only the verified
// prefix survives; the draft receives only committed target features.
struct VerifyResult { std::vector<int> output; int next = -1; int accepted = 0; };
inline VerifyResult verify_greedy_ids(int anchor,const std::vector<int>& proposed,const std::vector<int>& picks,const Model& model) {
    require(picks.size()==proposed.size()+1,"verification picks shape mismatch");
    VerifyResult r; r.output.push_back(anchor);
    if (model.is_eos(anchor)) return r;
    for (size_t i = 0; i < proposed.size(); ++i) {
        const int expected = picks[i];
        if (proposed[i] != expected) { r.next = expected; return r; }
        r.output.push_back(expected); ++r.accepted;
        if (model.is_eos(expected)) return r;
    }
    r.next=picks.back();return r;
}
inline VerifyResult verify_greedy(int anchor,const std::vector<int>& proposed,const Batch& logits,const Model& model) {
    std::vector<int> picks;for(const auto& row:logits)picks.push_back(argmax(row));
    return verify_greedy_ids(anchor,proposed,picks,model);
}
} // namespace strata::minicpm5
