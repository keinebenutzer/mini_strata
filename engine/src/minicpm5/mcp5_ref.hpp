// Scalar/parallel CPU reference for MiniCPM5. This is the numerical oracle for
// a future batched CUDA forward pass, NOT the production low-VRAM engine.
#pragma once
#include "mcp5_model.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

namespace strata::minicpm5 {

inline float sigmoid(float x) { return x >= 0 ? 1.0f / (1.0f + std::exp(-x)) : std::exp(x) / (1.0f + std::exp(x)); }
inline Vec rms(const Vec& x, const Vec& w, float eps) {
    require(x.size() == w.size() && !x.empty(), "RMS shape mismatch");
    double sum = 0;
    for (float a : x) sum += static_cast<double>(a) * a;
    const float s = static_cast<float>(1.0 / std::sqrt(sum / x.size() + eps));
    Vec y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * s * w[i];
    return y;
}
inline void add(Vec& y, const Vec& x, float scale = 1.0f) {
    require(x.size() == y.size(), "residual shape mismatch");
    for (size_t i = 0; i < y.size(); ++i) y[i] += x[i] * scale;
}

// Reference GEMV: keep the original GGUF mapped and dequantize one row at a
// time. No full-size FP32 expansion of the model/expert tensors.
class Matvec {
public:
    explicit Matvec(int threads) : threads_(threads) { require(threads > 0 && threads <= 256, "invalid thread count"); }
    virtual ~Matvec() = default;
    virtual const char* name() const { return "cpu-reference"; }
    virtual Vec mul(const Tensor& w, const Vec& x) {
        require(w.present() && w.experts == 1 && x.size() == static_cast<size_t>(w.in), "GEMV shape: " + w.name);
        Vec y(w.out);
        auto row_dot=[&](int r) {
            float sum = 0;
            const uint8_t* p = w.row(r);
            if (w.type == 0) {
                // memcpy avoids assuming the mmap storage has a float object lifetime.
                for (int j = 0; j < w.in; ++j) {
                    float a; std::memcpy(&a, p + 4 * static_cast<size_t>(j), sizeof(a));
                    sum += a * x[j];
                }
            } else {
                float block[256];
                for (int j = 0; j < w.in; j += w.be, p += w.bb) {
                    decode_block(w.type, p, block);
                    for (int i = 0; i < w.be; ++i) sum += block[i] * x[j+i];
                }
            }
            y[r] = sum;
        };
        if(threads_==1||w.out<64){for(int r=0;r<w.out;++r)row_dot(r);}
        else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
            for(int r=0;r<w.out;++r)row_dot(r);
        }
        return y;
    }
private:
    int threads_;
};

inline Vec feed_forward(Matvec& mv, const Ffn& w, const Vec& x, int expert = -1) {
    const auto select = [expert](const Tensor& t) { return expert < 0 ? t : t.matrix(expert); };
    Vec g = mv.mul(select(w.gate), x), u = mv.mul(select(w.up), x);
    require(g.size() == u.size(), "SwiGLU shape mismatch");
    for (size_t i = 0; i < g.size(); ++i) g[i] = g[i] * sigmoid(g[i]) * u[i];
    return mv.mul(select(w.down), g);
}

struct Route { int id; float weight; };
// The correction bias ranks the experts; it must not enter their mixture weights.
inline std::vector<Route> route(const Vec& logits, const Vec& bias, int topk, bool normalize, float scale) {
    require(logits.size() == bias.size() && topk > 0 && static_cast<size_t>(topk) <= logits.size(), "router shape mismatch");
    Vec probability(logits.size()), score(logits.size());
    std::vector<int> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0);
    for (size_t i = 0; i < logits.size(); ++i) {
        require(std::isfinite(logits[i]) && std::isfinite(bias[i]), "non-finite router input");
        probability[i] = sigmoid(logits[i]); score[i] = probability[i] + bias[i];
    }
    std::partial_sort(ids.begin(), ids.begin() + topk, ids.end(), [&](int a, int b) {
        return score[a] == score[b] ? a < b : score[a] > score[b];
    });
    float sum = 0;
    for (int i = 0; i < topk; ++i) sum += probability[ids[i]];
    // Same normalization safeguard as the reference MoE graph: do not divide by zero.
    const float denom = normalize ? std::max(sum, 6.103515625e-5f) : 1.0f;
    std::vector<Route> result;
    for (int i = 0; i < topk; ++i) result.push_back({ids[i], probability[ids[i]] / denom * scale});
    return result;
}

// MiniCPM5's converter leaves Q/K in split-half (NeoX) rotary layout.
inline void rotary(Vec& x, int heads, int dim, int n_rot, int pos, float theta, float factor) {
    require(x.size() == static_cast<size_t>(heads) * dim, "RoPE shape mismatch");
    for (int i = 0; i < n_rot / 2; ++i) {
        const float a = static_cast<float>(pos) / factor * std::pow(theta, -2.0f * i / n_rot);
        const float c = std::cos(a), s = std::sin(a);
        for (int h = 0; h < heads; ++h) {
            const size_t j = static_cast<size_t>(h) * dim + i, k = j + n_rot/2;
            const float p = x[j], q = x[k];
            x[j] = p * c - q * s; x[k] = p * s + q * c;
        }
    }
}
struct Kv { Vec k, v; };
inline Vec attention(const Geometry& g, const Vec& q, const Kv& kv, int pos) {
    const int d = g.head_dim, kd = g.kvdim();
    require(q.size() == static_cast<size_t>(g.qdim()) && kv.k.size() >= static_cast<size_t>(pos+1) * kd &&
            kv.v.size() >= static_cast<size_t>(pos+1) * kd, "attention cache shape mismatch");
    Vec out(g.qdim()), scores(static_cast<size_t>(pos) + 1);
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    for (int h = 0; h < g.heads; ++h) {
        const int kh = h / (g.heads / g.kv_heads);
        const float* query = q.data() + static_cast<size_t>(h) * d;
        float m = -std::numeric_limits<float>::infinity();
        for (int t = 0; t <= pos; ++t) {
            const float* k = kv.k.data() + static_cast<size_t>(t) * kd + kh*d;
            float dot = 0;
            for (int j = 0; j < d; ++j) dot += query[j] * k[j];
            scores[t] = dot * scale; m = std::max(m, scores[t]);
        }
        double sum = 0;
        for (float& s : scores) { s = std::exp(s-m); sum += s; }
        float* y = out.data() + static_cast<size_t>(h) * d;
        for (int t = 0; t <= pos; ++t) {
            const float* v = kv.v.data() + static_cast<size_t>(t) * kd + kh*d;
            const float w = static_cast<float>(scores[t] / sum);
            for (int j = 0; j < d; ++j) y[j] += w * v[j];
        }
    }
    return out;
}

class Session {
public:
    Session(const Model& model, Matvec& backend, int context) : m_(model), mv_(backend), cap_(context), kv_(model.g.layers) {
        require(context > 0 && context <= m_.g.ctx, "context exceeds model limit");
    }
    int pos() const { return pos_; }
    void reset() { pos_ = 0; for (auto& k : kv_) { k.k.clear(); k.v.clear(); } }
    void rollback(int keep) {
        require(keep >= 0 && keep <= pos_, "invalid KV rollback");
        const size_t n = static_cast<size_t>(keep) * m_.g.kvdim();
        for (auto& k : kv_) { k.k.resize(n); k.v.resize(n); }
        pos_ = keep;
    }
    Vec forward(int id, bool want_logits = true) {
        const Geometry& g = m_.g;
        require(id >= 0 && id < g.vocab, "token out of range");
        require(pos_ < cap_, "context exhausted (no context shift)");
        Vec h = unpack(m_.embd, id);
        // If a computation fails, restore the prefix rather than leave a partially updated cache.
        try {
            for (int l = 0; l < g.layers; ++l) {
                const auto& w = m_.layer[l];
                const Vec x = rms(h, w.attn_norm, g.eps);
                Vec q = mv_.mul(w.q, x), k = mv_.mul(w.k, x), v = mv_.mul(w.v, x);
                const Vec gate = mv_.mul(w.gate, x);
                rotary(q, g.heads, g.head_dim, g.rotary, pos_, g.theta, g.rope_factor);
                rotary(k, g.kv_heads, g.head_dim, g.rotary, pos_, g.theta, g.rope_factor);
                auto& cache = kv_[l];
                cache.k.insert(cache.k.end(), k.begin(), k.end());
                cache.v.insert(cache.v.end(), v.begin(), v.end());
                Vec y = attention(g, q, cache, pos_);
                for (size_t i = 0; i < y.size(); ++i) y[i] *= sigmoid(gate[i]);
                add(h, mv_.mul(w.o, y));
                const Vec z = rms(h, w.ffn_norm, g.eps);
                if (l < g.dense_layers) add(h, feed_forward(mv_, w.dense, z));
                else {
                    const auto selection = route(mv_.mul(w.router, z), w.router_bias, g.topk, g.route_norm, g.route_scale);
                    Vec mixture(g.hidden, 0.0f);
                    for (const auto& r : selection) add(mixture, feed_forward(mv_, w.routed, z, r.id), r.weight);
                    if (g.shared) add(mixture, feed_forward(mv_, w.shared, z));
                    add(h, mixture);
                }
                for (float value : h) if (!std::isfinite(value)) require(false, "non-finite activation at layer " + std::to_string(l));
            }
            Vec logits;
            if (want_logits) {
                logits = mv_.mul(m_.output, rms(h, m_.out_norm, g.eps));
                for (float v : logits) if (!std::isfinite(v)) require(false, "non-finite output logits");
            }
            ++pos_;
            return logits;
        } catch (...) {
            rollback(pos_);
            throw;
        }
    }
private:
    const Model& m_;
    Matvec& mv_;
    int cap_, pos_ = 0;
    std::vector<Kv> kv_;
};
} // namespace strata::minicpm5
