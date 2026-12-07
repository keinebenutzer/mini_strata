#pragma once
#include "mcp5_draft.hpp"
namespace strata::minicpm5 {
struct CudaOptions {
    int device=0, expert_mib=2000, headroom_mib=192, expert_workers=0;
    std::string kv="q4_0";
    bool fast_cpu=true, mmvq=false, perf=false, warp_gemv=false, kquant_gemv=false, stage4=false, stage5=false;
    bool native_experts=true, stage5_graph=false;
    // Stage 7 is opt-in. Larger batches use Strata's native INT8 TC path.
    int tc_min_rows=0;
    bool greedy_gpu=false, cache_frequency=false;
    // 0 = Stage 7 attention; 128/256/512 = split-context softmax/value.
    int attention_tile=0;
    std::string verify_mode="serial";
    bool prefix_reuse=true;
    int cpu_x4=1; // Stage-3 compatibility; -1 follows the Strata per-expert batch policy.
};
struct CudaBackend {
    std::unique_ptr<BatchMatvec> mv;
    std::unique_ptr<Cache> target, draft;
};
#ifdef MCP5_CUDA
CudaBackend make_cuda(const Model&, const DraftModel*, int ctx, int threads, const CudaOptions&);
#endif
} // namespace
