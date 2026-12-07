// Native MiniCPM5 batched forward and cache contract. MIT, as the parent engine.
#pragma once
#include "mcp5_ref.hpp"
#include <memory>

namespace strata::minicpm5 {
using Batch = std::vector<Vec>;

// A backend can accelerate matrices, experts and KV independently. CPU remains
// the exact-weight scalar oracle; GPU arithmetic and KV quantization are optional.
struct ExpertJob { int id; Batch input; };
class Cache;

class BatchMatvec : public Matvec {
public:
    using Matvec::Matvec;
    virtual Batch mul_batch(const Tensor& w, const Batch& x) {
        require(!x.empty() && x.size() <= 8, "matrix batch must have 1..8 rows");
        Batch y;
        y.reserve(x.size());
        for (const auto& a : x) y.push_back(mul(w, a));
        return y;
    }
    virtual std::vector<Batch> project(const std::vector<Tensor>& weights, const Batch& x) {
        std::vector<Batch> y; y.reserve(weights.size());
        for(const auto& w:weights)y.push_back(mul_batch(w,x));
        return y;
    }
    virtual Batch target_attention(const Layer&,const Geometry&,Cache&,int layer,int start,const Batch& x);
    // Produce the post-attention residual, normalized FFN input and router logits.
    // The CUDA backend can keep the intermediate values on device until routing.
    virtual void prepare_layer(const Layer& w,const Geometry& g,Cache& cache,int layer,int start,
                               Batch& h,Batch& z,Batch& rlog);
    virtual Batch ffn(const Ffn& f,const Batch& x,int expert=-1);
    virtual std::vector<Batch> experts(const Ffn& f,const std::vector<ExpertJob>& jobs);
    // Last result is the shared FFN. Backends may execute it concurrently
    // with the independent routed experts without changing reduction order.
    virtual std::vector<Batch> experts_shared(const Ffn& f,const std::vector<ExpertJob>& jobs,
                                              const Ffn& shared,const Batch& x) {
        auto y=experts(f,jobs);y.push_back(ffn(shared,x));return y;
    }
    // Optional resident target path. No speculative state is committed here;
    // BatchSession still owns the positional KV transaction and feature taps.
    virtual bool resident_forward(const Model&,Cache&,int,Batch&,const std::vector<int>&,Batch&) { return false; }
    virtual bool resident_begin(const Batch&) { return false; }
    virtual void resident_layer(const Layer&,const Geometry&,Cache&,int,int,int) { require(false,"resident layer unsupported"); }
    virtual Batch resident_read(int,int) { require(false,"resident read unsupported"); return {}; }
    virtual void prepare_expert(const Ffn&, int) {}
    // True when a newly selected cache requires the first prompt to be
    // recomputed with the fixed placement. Subsequent requests stay unchanged.
    virtual bool freeze_experts() { return false; }
    virtual bool cache_calibrating() const { return false; }
    virtual std::vector<int> greedy_head(const Tensor&,const Batch&);
    // Optional resident DSpark head. The confidence projection may use the
    // ordinary matrix workspace between these calls.
    virtual bool draft_begin_logits(const Tensor&,const Batch&) { return false; }
    virtual int draft_pick(const Tensor&,const Vec&,int,int) { throw std::runtime_error("resident draft head unavailable"); }
    virtual void stats() const {}
};

inline Batch norm_batch(const Batch& x, const Vec& w, float eps) {
    Batch y;
    y.reserve(x.size());
    for (const auto& a : x) y.push_back(rms(a, w, eps));
    return y;
}
inline void add_batch(Batch& x, const Batch& y) {
    require(x.size() == y.size(), "residual batch mismatch");
    for (size_t i = 0; i < x.size(); ++i) add(x[i], y[i]);
}
inline void head_norm(Vec& x, const Vec& w, float eps) {
    require(!w.empty() && x.size() % w.size() == 0, "head norm mismatch");
    for (size_t i = 0; i < x.size(); i += w.size()) {
        double ss = 0;
        for (size_t j = 0; j < w.size(); ++j) ss += double(x[i+j]) * x[i+j];
        const float scale = float(1.0 / std::sqrt(ss / w.size() + eps));
        for (size_t j = 0; j < w.size(); ++j) x[i+j] = x[i+j] * scale * w[j];
    }
}
inline Batch BatchMatvec::ffn(const Ffn& f, const Batch& x, int expert) {
    auto t = [expert](const Tensor& w) { return expert < 0 ? w : w.matrix(expert); };
    Batch g = mul_batch(t(f.gate), x), u = mul_batch(t(f.up), x);
    for (size_t i = 0; i < g.size(); ++i) {
        require(g[i].size() == u[i].size(), "SwiGLU batch mismatch");
        for (size_t j = 0; j < g[i].size(); ++j) g[i][j] = g[i][j] * sigmoid(g[i][j]) * u[i][j];
    }
    return mul_batch(t(f.down), g);
}
inline Batch ffn_batch(BatchMatvec& mv,const Ffn& f,const Batch& x,int expert=-1) {return mv.ffn(f,x,expert);}
inline std::vector<Batch> BatchMatvec::experts(const Ffn& f,const std::vector<ExpertJob>& jobs) {
    std::vector<Batch> y;y.reserve(jobs.size());
    for(const auto& j:jobs){prepare_expert(f,j.id);y.push_back(ffn(f,j.input,j.id));}
    return y;
}

// Cache writes are positional and overwrite tentative suffixes. A rollback is
// logical: no rejected row can be read because attend() receives explicit limits.
class Cache {
public:
    explicit Cache(Geometry geometry, int cap) : g(std::move(geometry)), capacity(cap) {
        require(capacity > 0 && capacity <= g.ctx, "invalid KV capacity");
    }
    virtual ~Cache() = default;
    const Geometry g;
    const int capacity;
    virtual void write(int layer, int start, const Batch& keys, const Batch& values) = 0;
    // start is the first query position. For noise blocks, all rows may attend
    // to the entire current block; for target verification, use causal prefixes.
    virtual Batch attend(int layer, int start, const Batch& queries, bool noncausal) = 0;
    virtual const char* name() const = 0;
    virtual size_t allocated_bytes() const = 0;
protected:
    void check(int layer, int start, size_t count) const {
        require(layer >= 0 && layer < g.layers && start >= 0 && count > 0 && count <= 8 &&
                size_t(start) + count <= size_t(capacity), "KV position or batch out of range");
    }
};
class CpuCache final : public Cache {
public:
    CpuCache(const Geometry& g, int cap) : Cache(g, cap), kv_(g.layers) {}
    const char* name() const override { return "cpu-f32"; }
    size_t allocated_bytes() const override {
        size_t n = 0; for (const auto& c : kv_) n += (c.k.capacity() + c.v.capacity()) * sizeof(float); return n;
    }
    void write(int layer, int start, const Batch& keys, const Batch& values) override {
        check(layer, start, keys.size()); require(keys.size() == values.size(), "KV batch mismatch");
        auto& c = kv_[layer]; const size_t width = g.kvdim();
        const size_t end = (size_t(start) + keys.size()) * width;
        if (c.k.size() < end) { c.k.resize(end); c.v.resize(end); }
        for (size_t i = 0; i < keys.size(); ++i) {
            require(keys[i].size() == width && values[i].size() == width, "KV row shape mismatch");
            std::copy(keys[i].begin(), keys[i].end(), c.k.begin() + (start+i)*width);
            std::copy(values[i].begin(), values[i].end(), c.v.begin() + (start+i)*width);
        }
    }
    Batch attend(int layer, int start, const Batch& q, bool noncausal) override {
        check(layer, start, q.size()); Batch y;
        for (size_t i = 0; i < q.size(); ++i) y.push_back(attention(g, q[i], kv_[layer], start + int(noncausal ? q.size()-1 : i)));
        return y;
    }
private:
    std::vector<Kv> kv_;
};

inline Batch BatchMatvec::target_attention(const Layer& w,const Geometry& g,Cache& cache,int layer,int start,const Batch& x) {
    auto projections=project({w.q,w.k,w.v,w.gate},x);
    Batch q=std::move(projections[0]),k=std::move(projections[1]),v=std::move(projections[2]),gate=std::move(projections[3]);
    for(size_t i=0;i<x.size();++i){
        rotary(q[i],g.heads,g.head_dim,g.rotary,start+int(i),g.theta,g.rope_factor);
        rotary(k[i],g.kv_heads,g.head_dim,g.rotary,start+int(i),g.theta,g.rope_factor);
    }
    cache.write(layer,start,k,v);Batch y=cache.attend(layer,start,q,false);
    for(size_t i=0;i<y.size();++i)for(size_t j=0;j<y[i].size();++j)y[i][j]*=sigmoid(gate[i][j]);
    return mul_batch(w.o,y);
}
inline void BatchMatvec::prepare_layer(const Layer& w,const Geometry& g,Cache& cache,int layer,int start,
                                      Batch& h,Batch& z,Batch& rlog) {
    Batch x=norm_batch(h,w.attn_norm,g.eps);
    add_batch(h,target_attention(w,g,cache,layer,start,x));
    z=norm_batch(h,w.ffn_norm,g.eps);
    if(layer>=g.dense_layers)rlog=mul_batch(w.router,z);
}
inline int argmax(const Vec& x) {
    require(!x.empty(), "empty logits");
    for (float v : x) if (!std::isfinite(v)) require(false, "non-finite logits");
    return int(std::max_element(x.begin(), x.end()) - x.begin());
}
inline std::vector<int> BatchMatvec::greedy_head(const Tensor& w,const Batch& x) {
    std::vector<int> ids;for(const auto& row:mul_batch(w,x))ids.push_back(argmax(row));return ids;
}
struct ForwardResult { Batch logits, features; std::vector<int> greedy; };

class BatchSession {
public:
    BatchSession(const Model& m, BatchMatvec& mv, Cache& cache, std::vector<int> taps = {})
        : m_(m), mv_(mv), cache_(cache), taps_(std::move(taps)) {
        require(cache.g.hidden == m.g.hidden && cache.g.layers == m.g.layers && cache.g.kvdim() == m.g.kvdim(), "target cache mismatch");
        for (int l : taps_) require(l >= 0 && l < m.g.layers, "invalid target feature layer");
    }
    int pos() const { return pos_; }
    void rollback(int keep) { require(keep >= 0 && keep <= pos_, "invalid target rollback"); pos_ = keep; }
    ForwardResult forward(const std::vector<int>& ids, bool all_logits = true, bool want_logits = true, bool greedy_only = false) {
        const auto& g = m_.g;
        require(!ids.empty() && ids.size() <= 8 && size_t(pos_) + ids.size() <= size_t(cache_.capacity), "target batch exceeds context");
        const size_t n = ids.size();
        Batch h; for (int id : ids) { require(id >= 0 && id < g.vocab, "invalid target token"); h.push_back(unpack(m_.embd, id)); }
        ForwardResult out;
        if (!taps_.empty()) out.features.assign(n, Vec(size_t(g.hidden) * taps_.size()));
        if(mv_.resident_forward(m_,cache_,pos_,h,taps_,out.features)) {
            // Native grouped backend completed the entire target forward.
        } else if(mv_.resident_begin(h)) {
            for(int l=0;l<g.layers;++l) {
                // The draft uses layer-input features, not the layer output.
                if(std::find(taps_.begin(),taps_.end(),l)!=taps_.end()) {
                    auto tap=mv_.resident_read(g.hidden,int(n));
                    for(size_t t=0;t<taps_.size();++t) if(taps_[t]==l)
                        for(size_t i=0;i<n;++i) std::copy(tap[i].begin(),tap[i].end(),out.features[i].begin()+t*g.hidden);
                }
                mv_.resident_layer(m_.layer[l],g,cache_,l,pos_,int(n));
            }
            // Always drain work, including no-logits prefill, before reusing scratch.
            h=mv_.resident_read(g.hidden,int(n));
        } else {
        // pos_ is only advanced after all layers succeed. Any partial suffix is
        // invisible on error and is overwritten by the next call.
        for (int l = 0; l < g.layers; ++l) {
            for (size_t t = 0; t < taps_.size(); ++t) if (taps_[t] == l)
                for (size_t i = 0; i < n; ++i) std::copy(h[i].begin(), h[i].end(), out.features[i].begin() + t*g.hidden);
            const auto& w = m_.layer[l];
            Batch z,rlog;
            mv_.prepare_layer(w,g,cache_,l,pos_,h,z,rlog);
            if (l < g.dense_layers) add_batch(h, ffn_batch(mv_, w.dense, z));
            else {
                std::vector<std::vector<Route>> routes;
                for (const auto& r : rlog) routes.push_back(route(r, w.router_bias, g.topk, g.route_norm, g.route_scale));
                // Group tokens by expert to share weights during batched verification.
                // Compute reductions in original router rank order, independent of grouping.
                std::vector<std::vector<Vec>> contributions(n, std::vector<Vec>(g.topk));
                struct Job { size_t row, rank; };
                std::vector<std::vector<Job>> jobs(g.experts);
                for (size_t i = 0; i < n; ++i) for (size_t r = 0; r < routes[i].size(); ++r)
                    jobs[routes[i][r].id].push_back({i,r});
                std::vector<ExpertJob> grouped;
                for (int e = 0; e < g.experts; ++e) if (!jobs[e].empty()) {
                    Batch input; for (const auto& j : jobs[e]) input.push_back(z[j.row]);
                    grouped.push_back({e,std::move(input)});
                }
                auto results=g.shared?mv_.experts_shared(w.routed,grouped,w.shared,z):mv_.experts(w.routed,grouped);
                require(results.size()==grouped.size()+size_t(g.shared!=0),"expert result count mismatch");
                for(size_t i=0;i<grouped.size();++i){
                    const auto& group=jobs[grouped[i].id];
                    for(size_t j=0;j<group.size();++j)contributions[group[j].row][group[j].rank]=std::move(results[i][j]);
                }
                Batch mixture(n, Vec(g.hidden, 0.0f));
                for (size_t i = 0; i < n; ++i) for (size_t r = 0; r < routes[i].size(); ++r)
                    add(mixture[i], contributions[i][r], routes[i][r].weight);
                if (g.shared) add_batch(mixture, results.back());
                add_batch(h, mixture);
            }
            for (const auto& row : h) for (float val : row) if (!std::isfinite(val)) require(false, "non-finite target activation at layer " + std::to_string(l));
        }
        }
        if (want_logits) {
            if (!all_logits) { Vec last = std::move(h.back()); h.clear(); h.push_back(std::move(last)); }
            auto normalized=norm_batch(h,m_.out_norm,g.eps);
            if(greedy_only)out.greedy=mv_.greedy_head(m_.output,normalized);
            else {
                out.logits=mv_.mul_batch(m_.output,normalized);
                for(const auto& row:out.logits)for(float val:row)require(std::isfinite(val),"non-finite target logits");
            }
        }
        pos_ += int(n);
        return out;
    }
private:
    const Model& m_; BatchMatvec& mv_; Cache& cache_;
    std::vector<int> taps_; int pos_ = 0;
};
} // namespace strata::minicpm5
