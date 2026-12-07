#pragma once
#include "mcp5_batch.hpp"
#ifdef MCP5_NATIVE_CPU
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/dot_x4_policy.hpp"
#endif
namespace strata::minicpm5 {
// SIMD kernels already in Strata, selected by its runtime ISA dispatcher. This
// uses Q8_K activations for K-quants; it is deliberately not the FP32 oracle.
class FastCpuMatvec : public BatchMatvec {
public:
    FastCpuMatvec(int threads, bool fast, int x4=0) : BatchMatvec(threads), threads_(threads), fast_(fast), x4_(x4) {
#ifndef MCP5_NATIVE_CPU
        require(!fast, "native CPU quant support not built; enable STRATA_MCP5_NATIVE_CPU");
#endif
    }
    const char* name() const override { return fast_ ? "cpu-native-quant" : "cpu-reference-batched"; }
    Vec mul(const Tensor& w, const Vec& x) override { return mul_batch(w, Batch{x})[0]; }
    Batch mul_batch(const Tensor& w, const Batch& x) override {
        require(w.present() && w.experts == 1 && !x.empty() && x.size() <= 8, "invalid CPU matrix batch");
        for (const auto& a : x) require(a.size() == size_t(w.in), "CPU matrix input mismatch");
#ifdef MCP5_NATIVE_CPU
        if (fast_ && (w.type == 12 || w.type == 13 || w.type == 14)) {
            using namespace strata::quant;
            const auto arith = default_arith(); const auto type = static_cast<Type>(w.type);
            const DotKernel* dot = dot_kernel(type, arith);
            const ActKernel* act = act_kernel(Type::Q8_K, arith);
            if (dot && act && dot->act == Type::Q8_K) {
                // 4-byte alignment for Q8_K blocks (292 bytes); independent rows.
                const size_t words = size_t(w.in/256)*kBlockQ8_K/sizeof(uint32_t);
                std::vector<std::vector<uint32_t>> q(x.size(), std::vector<uint32_t>(words));
                for (size_t i = 0; i < x.size(); ++i) act->fn(x[i].data(), q[i].data(), w.in);
                Batch y(x.size(), Vec(w.out));
                const DotX4Kernel* dot4=dot_x4_enabled(x4_,int(x.size()))?dot_x4_kernel(type,arith):nullptr;
                const bool four=dot4&&dot4->act==Type::Q8_K;
                const int step=four?4:1, groups=(w.out+step-1)/step;
                auto row_dot=[&](int group){
                    const int r=group*step;
                    for(size_t i=0;i<x.size();++i){
                        if(four&&r+4<=w.out)dot4->fn(w.in,&y[i][r],w.row(r),w.row_bytes,q[i].data());
                        else for(int j=r;j<std::min(r+step,w.out);++j)dot->fn(w.in,&y[i][j],w.row(j),q[i].data());
                    }
                };
                if(threads_==1||w.out<64){for(int r=0;r<groups;++r)row_dot(r);}
                else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
                    for(int r=0;r<groups;++r)row_dot(r);
                }
                return y;
            }
        }
#endif
        Batch y; y.reserve(x.size());
        for (const auto& a : x) y.push_back(Matvec::mul(w, a));
        return y;
    }
private:
    int threads_; bool fast_; int x4_;
};
} // namespace strata::minicpm5
