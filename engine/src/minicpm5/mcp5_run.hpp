#pragma once
#include "mcp5_draft.hpp"
#include "mcp5_fast_cpu.hpp"
#include "mcp5_cuda.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <iomanip>
namespace strata::minicpm5 {
using RunClock=std::chrono::steady_clock;
inline void print_draft_info(const DraftModel& d) {
    std::cout << "draft_arch=dflash variant=dspark sample_from_anchor=1 has_markov_context=0 layers=" << d.g.layers
              << " hidden=" << d.g.hidden << " q_heads=" << d.g.heads << " kv_heads=" << d.g.kv_heads
              << " head_dim=" << d.g.head_dim << " block=" << d.block << " markov_rank=" << d.rank
              << " mask=" << d.mask << " confidence_head=" << d.conf.present() << " target_layers=";
    for(int l:d.taps)std::cout << l << ',';
    std::cout << "\ndraft weights: metadata, required tensor shapes, quantization and mapped bounds OK\n";
}
inline void write_logits(const std::string& path, const Vec& logits) {
    if(path.empty())return;
    std::ifstream existing(path,std::ios::binary);
    require(!existing.good(),"refusing to overwrite logits file");
    std::ofstream out(path,std::ios::binary);
    require(out.good(),"cannot open logits file");
    out.write(reinterpret_cast<const char*>(logits.data()),static_cast<std::streamsize>(logits.size()*sizeof(float)));
    require(out.good(),"cannot write logits file");
}
inline void print_top(const Vec& logits) {
    std::vector<size_t> ids(logits.size());std::iota(ids.begin(),ids.end(),0);
    size_t n=std::min<size_t>(10,ids.size());
    std::partial_sort(ids.begin(),ids.begin()+n,ids.end(),[&](size_t a,size_t b){return logits[a]==logits[b]?a<b:logits[a]>logits[b];});
    std::cout<<"TOP";for(size_t i=0;i<n;++i)std::cout<<' '<<ids[i]<<':'<<std::setprecision(8)<<logits[ids[i]];std::cout<<'\n';
}
struct BatchedResources {
    // Matvec owns graph resources and must be destroyed before the caches whose
    // pointers those graphs capture. Members are destroyed in reverse order.
    std::unique_ptr<Cache> target_cache,draft_cache;
    std::unique_ptr<BatchMatvec> mv;
};
inline BatchedResources make_batched_resources(const Model& m,const DraftModel* d,int ctx,int threads,
                                               const std::string& backend,const CudaOptions& options) {
    BatchedResources resources;
    auto& mv=resources.mv;auto& target_cache=resources.target_cache;auto& draft_cache=resources.draft_cache;
    if(backend=="cuda") {
#ifdef MCP5_CUDA
        auto b=make_cuda(m,d,ctx,threads,options);
        mv=std::move(b.mv);target_cache=std::move(b.target);draft_cache=std::move(b.draft);
#else
        (void)options;
        throw std::runtime_error("CUDA backend not built; configure STRATA_MCP5_CUDA=ON");
#endif
    }else{
        require(backend=="cpu"||backend=="cpu-fast","invalid backend: "+backend);
        mv=std::make_unique<FastCpuMatvec>(threads,backend=="cpu-fast");target_cache=std::make_unique<CpuCache>(m.g,ctx);
        if(d)draft_cache=std::make_unique<CpuCache>(d->g,ctx);
    }
    return resources;
}
inline int run_batched(const Model& m,const DraftModel* d,const std::vector<int>& tokens,int gen,int ctx,int threads,
                const std::string& backend,int pp_batch,int draft_max,float p_min,bool trace,const std::string& logits_path,
                const CudaOptions& options) {
    auto resources=make_batched_resources(m,d,ctx,threads,backend,options);
    auto& mv=resources.mv;auto& target_cache=resources.target_cache;auto& draft_cache=resources.draft_cache;
    std::cout << "backend=" << mv->name() << " threads=" << threads << " ctx=" << ctx << " kv=" << target_cache->name()
              << " prefill_batch=" << pp_batch << " draft_max=" << (d?draft_max:0) << '\n';
    BatchSession target(m,*mv,*target_cache,d?d->taps:std::vector<int>{});
    std::unique_ptr<DraftSession> draft;if(d)draft=std::make_unique<DraftSession>(*d,m,*mv,*draft_cache);
    Vec logits;auto begin=RunClock::now();
    auto prefill=[&](bool want_logits){
        for(size_t p=0;p<tokens.size();) {
            size_t end=std::min(tokens.size(),p+size_t(pp_batch));std::vector<int> input(tokens.begin()+p,tokens.begin()+end);
            auto r=target.forward(input,false,want_logits&&end==tokens.size());if(draft)draft->inject(r.features);
            if(want_logits&&end==tokens.size())logits=std::move(r.logits.back());
            p=end;std::cerr<<"prefill "<<p<<'/'<<tokens.size()<<'\n';
        }
    };
    prefill(true);
    if(mv->freeze_experts()){
        target.rollback(0);if(draft)draft->rollback(0);
        std::cerr<<"stage7_rebuild_prompt tokens="<<tokens.size()<<'\n';prefill(true);mv->freeze_experts();
    }
    auto prefilled=RunClock::now();print_top(logits);write_logits(logits_path,logits);
    int generated=0;uint64_t forward_rows=0,rounds=0,proposed_total=0,accepted_total=0,draft_rounds=0;
    double draft_s=0,verify_s=0,inject_s=0;int anchor=argmax(logits);auto decode_start=RunClock::now();
    auto emit=[&](int id){std::cout<<"TOKEN "<<id<<'\n'<<std::flush;++generated;};
    while(generated<gen) {
        if(m.is_eos(anchor)||generated+1==gen){emit(anchor);break;}
        if(!draft){emit(anchor);auto r=target.forward({anchor},true,true,options.greedy_gpu);++rounds;++forward_rows;anchor=options.greedy_gpu?r.greedy[0]:argmax(r.logits[0]);continue;}
        require(target.pos()==draft->pos(),"target/draft prefix mismatch");
        int count=std::min(draft_max,gen-generated-1);auto t0=RunClock::now();auto proposed=draft->propose(anchor,count,p_min);
        draft_s+=std::chrono::duration<double>(RunClock::now()-t0).count();proposed_total+=proposed.size();++draft_rounds;
        std::vector<int> verify{anchor};verify.insert(verify.end(),proposed.begin(),proposed.end());
        int old=target.pos();t0=RunClock::now();auto r=target.forward(verify,true,true,options.greedy_gpu);
        auto result=options.greedy_gpu?verify_greedy_ids(anchor,proposed,r.greedy,m):verify_greedy(anchor,proposed,r.logits,m);
        verify_s+=std::chrono::duration<double>(RunClock::now()-t0).count();++rounds;forward_rows+=verify.size();accepted_total+=result.accepted;
        target.rollback(old+int(result.output.size()));
        if(trace){std::cerr<<"DRAFT anchor="<<anchor<<" proposed=";for(int id:proposed)std::cerr<<id<<',';std::cerr<<" accepted="<<result.accepted<<" next="<<result.next<<'\n';}
        for(int id:result.output)emit(id);
        if(result.next<0||generated>=gen)break;
        r.features.resize(result.output.size());t0=RunClock::now();draft->inject(r.features);
        inject_s+=std::chrono::duration<double>(RunClock::now()-t0).count();anchor=result.next;
    }
    double pp=std::chrono::duration<double>(prefilled-begin).count(),tg=std::chrono::duration<double>(RunClock::now()-decode_start).count();
    std::cerr<<"prefill_tokens="<<tokens.size()<<" prefill_seconds="<<pp<<" prefill_tps="<<tokens.size()/pp
             <<" generated="<<generated<<" decode_seconds="<<tg<<" decode_tps="<<(tg>0?generated/tg:0)
             <<" target_forward_rows="<<forward_rows<<" target_rounds="<<rounds<<'\n';
    if(draft)std::cerr<<"draft_proposed="<<proposed_total<<" draft_accepted="<<accepted_total<<" draft_rounds="<<draft_rounds
             <<" draft_acceptance="<<(proposed_total?double(accepted_total)/proposed_total:0)
             <<" draft_seconds="<<draft_s<<" verify_seconds="<<verify_s<<" inject_seconds="<<inject_s<<'\n';
    mv->stats();return 0;
}
} // namespace
