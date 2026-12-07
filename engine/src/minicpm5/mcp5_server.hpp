// Native Strata line protocol. Model, KV buffers and graph allocations live
// for the entire process. Only the logical committed prefix changes.
#pragma once
#include "mcp5_run.hpp"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace strata::minicpm5 {
namespace native {
// Single stdin reader. STOP is observed at forward boundaries. The GPU and
// all session state are owned exclusively by the inference thread.
class Input {
    struct State { std::mutex mu; std::condition_variable cv; std::deque<std::string> lines; bool eof=false; };
    std::shared_ptr<State> state_=std::make_shared<State>();
    std::thread reader_;
public:
    Input():reader_([s=state_]{
        std::string line;
        while(std::getline(std::cin,line)) {
            if(!line.empty()&&line.back()=='\r')line.pop_back();
            bool quit=line=="QUIT";
            {std::lock_guard<std::mutex> l(s->mu);s->lines.push_back(std::move(line));}
            s->cv.notify_one();if(quit)break;
        }
        {std::lock_guard<std::mutex> l(s->mu);s->eof=true;}s->cv.notify_one();
    }){}
    ~Input(){if(reader_.joinable()) {bool done;{std::lock_guard<std::mutex> l(state_->mu);done=state_->eof;}
        if(done)reader_.join();else reader_.detach();}}
    bool next(std::string& line){std::unique_lock<std::mutex> l(state_->mu);state_->cv.wait(l,[&]{return state_->eof||!state_->lines.empty();});
        if(state_->lines.empty())return false;line=std::move(state_->lines.front());state_->lines.pop_front();return true;}
    bool stop(){std::lock_guard<std::mutex> l(state_->mu);bool stopped=false;
        while(!state_->lines.empty()&&state_->lines.front()=="STOP"){state_->lines.pop_front();stopped=true;}return stopped;}
};
inline int integer(const std::string& s,int lo,int hi){size_t n=0;long long v=std::stoll(s,&n);require(n==s.size()&&v>=lo&&v<=hi,"invalid integer: "+s);return int(v);}
inline double number(const std::string& s,double lo,double hi){size_t n=0;double v=std::stod(s,&n);require(n==s.size()&&std::isfinite(v)&&v>=lo&&v<=hi,"invalid number: "+s);return v;}
struct Request {
    int limit=0,top_k=0,last_n=64,pen_from=0,hold_n=0,hold_id=-1;
    double temp=0,top_p=1,min_p=0,repeat=1,freq=0,present=0;
    uint64_t seed=0;bool cache=true,checkpoint=true,ignore_eos=false,prefill=false;
    std::vector<int> ids;
    bool greedy()const{return temp==0&&repeat==1&&freq==0&&present==0;}
};
inline Request parse(const std::string& line,int ctx,int vocab){
    std::istringstream ss(line);std::string cmd,s;Request r;
    require(bool(ss>>cmd>>s)&&cmd=="GEN","expected: GEN <max_new> [key=value ...] <ids>");r.limit=integer(s,0,ctx);
    bool have_ids=false;
    while(ss>>s){
        require(!have_ids,"unexpected data after token IDs");auto eq=s.find('=');
        if(eq==std::string::npos){
            require(!s.empty()&&s.back()!=',',"invalid token list");std::istringstream ts(s);std::string id;
            while(std::getline(ts,id,',')){require(r.ids.size()<size_t(ctx),"prompt exceeds context");r.ids.push_back(integer(id,0,vocab-1));}
            have_ids=true;continue;
        }
        auto k=s.substr(0,eq),v=s.substr(eq+1);
        if(k=="temperature")r.temp=number(v,0,100);
        else if(k=="top_p")r.top_p=number(v,1e-12,1);
        else if(k=="top_k")r.top_k=integer(v,0,1048576);
        else if(k=="min_p")r.min_p=number(v,0,1);
        else if(k=="penalty_repeat")r.repeat=number(v,1e-6,100);
        else if(k=="penalty_freq")r.freq=number(v,-100,100);
        else if(k=="penalty_present")r.present=number(v,-100,100);
        else if(k=="penalty_last_n")r.last_n=integer(v,0,1048576);
        else if(k=="pen_from")r.pen_from=integer(v,0,ctx);
        else if(k=="seed"){size_t n=0;require(!v.empty()&&v[0]!='-',"invalid seed");r.seed=std::stoull(v,&n);require(n==v.size(),"invalid seed");}
        else if(k=="cache_prompt")r.cache=integer(v,0,1)!=0;
        else if(k=="ckpt")r.checkpoint=integer(v,0,1)!=0;
        else if(k=="ignore_eos")r.ignore_eos=integer(v,0,1)!=0;
        else if(k=="prefill")r.prefill=integer(v,0,1)!=0;
        else if(k=="hold"){auto c=v.find(':');require(c!=std::string::npos,"hold requires count:token");r.hold_n=integer(v.substr(0,c),1,1048576);r.hold_id=integer(v.substr(c+1),0,vocab-1);}
        else if(k=="loop_passes"&&v=="1"){}
        else throw std::runtime_error("unsupported GEN key: "+k);
    }
    require(have_ids&&!r.ids.empty()&&r.ids.size()+size_t(r.limit)<=size_t(ctx),"prompt + generation must fit context");
    require(!r.prefill||r.limit==0,"prefill=1 requires max_new=0");return r;
}
inline int sample(Vec logits,const Request& r,const std::vector<int>& history,std::mt19937_64& rng){
    if(r.repeat!=1||r.freq!=0||r.present!=0){
        std::unordered_map<int,int> counts;size_t first=std::max(size_t(r.pen_from),history.size()>size_t(r.last_n)?history.size()-r.last_n:0);
        for(size_t i=first;i<history.size();++i)++counts[history[i]];
        for(auto [id,n]:counts){float& v=logits[id];v=float((v<0?v*r.repeat:v/r.repeat)-r.freq*n-r.present);}
    }
    for(float v:logits)require(std::isfinite(v),"nonfinite target logits");
    if(r.temp==0)return argmax(logits);
    std::vector<int> order(logits.size());std::iota(order.begin(),order.end(),0);
    size_t k=r.top_k?std::min(size_t(r.top_k),order.size()):order.size();
    std::partial_sort(order.begin(),order.begin()+k,order.end(),[&](int a,int b){return logits[a]==logits[b]?a<b:logits[a]>logits[b];});
    order.resize(k);std::vector<double> p;p.reserve(k);double sum=0;
    for(int id:order){double w=std::exp((double(logits[id])-logits[order[0]])/r.temp);if(w<r.min_p)break;p.push_back(w);sum+=w;}
    double accum=0;size_t keep=0;do{accum+=p[keep++];}while(keep<p.size()&&accum<r.top_p*sum);
    p.resize(keep);std::discrete_distribution<size_t> dist(p.begin(),p.end());return order[dist(rng)];
}
inline double millis(RunClock::time_point t){return std::chrono::duration<double,std::milli>(RunClock::now()-t).count();}
inline void err(std::string s){for(char& c:s)if(c=='\n'||c=='\r')c=' ';std::cout<<"ERR "<<s<<'\n'<<std::flush;}
} // native

inline int serve_native(const Model& m,const DraftModel* d,int ctx,int threads,const std::string& backend,
                        int pp_batch,int draft_max,float p_min,bool trace,const CudaOptions& options){
    auto res=make_batched_resources(m,d,ctx,threads,backend,options);auto& mv=*res.mv;
    BatchSession target(m,mv,*res.target_cache,d?d->taps:std::vector<int>{});
    std::unique_ptr<DraftSession> draft;if(d)draft=std::make_unique<DraftSession>(*d,m,mv,*res.draft_cache);
    std::vector<int> prefix;prefix.reserve(ctx);native::Input input;
    std::cout<<"INFO arch=minicpm5_moe engine=minicpm5-stage9 kv="<<res.target_cache->name()<<" vocab="<<m.g.vocab
             <<" batch_slots=0 conversation_cache_slots=1 draft="<<(d?"dspark":"none")<<" verify="<<options.verify_mode<<" eog_ids=";
    for(size_t i=0;i<m.eos.size();++i)std::cout<<(i?",":"")<<m.eos[i];
    if(m.eos.empty())std::cout<<"-";
    std::cout<<'\n'
             <<"READY "<<ctx<<" stop hold\n"<<std::flush;
    auto rollback=[&](int keep){target.rollback(keep);if(draft)draft->rollback(keep);prefix.resize(keep);};
    auto assert_prefix=[&]{require(target.pos()==int(prefix.size())&&(!draft||draft->pos()==target.pos()),"native prefix mismatch");};
    std::string line;
    while(input.next(line)){
        if(line=="QUIT")break;if(line.empty()||line=="STOP")continue;
        if(line=="INFO"){std::cout<<"INFO arch=minicpm5_moe engine=minicpm5-stage9 context="<<ctx<<" cached_tokens="<<prefix.size()<<'\n'<<std::flush;continue;}
        if(line=="RESET"){rollback(0);std::cout<<"OK RESET\n"<<std::flush;continue;}
        native::Request r;try{r=native::parse(line,ctx,m.g.vocab);}catch(const std::exception& e){native::err(e.what());continue;}
        // Request errors before mutation are recoverable. A forward failure may
        // leave CUDA resources incomplete: terminate rather than reuse them.
        try{
            assert_prefix();auto pp_start=RunClock::now();size_t reused=0;
            if(options.prefix_reuse&&r.cache&&!mv.cache_calibrating())while(reused<prefix.size()&&reused+1<r.ids.size()&&prefix[reused]==r.ids[reused])++reused;
            // Recompute the final prompt position for its logits. Earlier
            // matching positions remain committed in both KV caches.
            rollback(int(reused));std::cout<<"RESUME "<<reused<<'\n'<<std::flush;
            const bool gpu_pick=options.greedy_gpu&&r.greedy();
            Vec logits;int first_pick=-1;bool stopped=input.stop();size_t read=reused;
            auto prefill=[&](bool report){
                while(!stopped&&read<r.ids.size()){
                    size_t end=std::min(r.ids.size(),read+size_t(pp_batch));std::vector<int> ids(r.ids.begin()+read,r.ids.begin()+end);
                    bool want=r.limit>0&&end==r.ids.size();
                    auto f=target.forward(ids,false,want,gpu_pick);if(draft)draft->inject(f.features);
                    prefix.insert(prefix.end(),ids.begin(),ids.end());read=end;assert_prefix();
                    if(want){if(gpu_pick)first_pick=f.greedy[0];else logits=std::move(f.logits.back());}
                    if(report)std::cout<<"PP "<<read<<' '<<r.ids.size()<<' '<<native::millis(pp_start)<<'\n'<<std::flush;
                    stopped=input.stop();
                }
            };
            prefill(true);
            // Frequency placement changes the first prompt's numerical path.
            // Recompute it before returning logits or keeping a reusable prefix.
            if(read==r.ids.size()&&mv.freeze_experts()){
                rollback(0);read=0;reused=0;
                std::cerr<<"stage7_rebuild_prompt tokens="<<r.ids.size()<<'\n';
                prefill(false);mv.freeze_experts();
            }
            double pp_ms=native::millis(pp_start);auto decode_start=RunClock::now();int generated=0;uint64_t offered=0,accepted=0;VerifyAudit audit;double draft_ms=0,verify_ms=0,inject_ms=0;
            bool seen_hold_end=false;std::string finish=stopped?"stop":"length";
            std::vector<int> history=r.ids;history.reserve(r.ids.size()+r.limit);
            std::mt19937_64 rng(r.seed?r.seed:(r.greedy()?uint64_t(0):uint64_t(std::random_device{}())));
            auto eos=[&](int id){return !r.ignore_eos&&m.is_eos(id);};
            auto held=[&]{return r.hold_n>0&&!seen_hold_end&&generated>=r.hold_n&&generated<r.limit;};
            auto emit=[&](int id){std::cout<<"T "<<id<<'\n'<<std::flush;history.push_back(id);++generated;if(id==r.hold_id)seen_hold_end=true;};
            // DSpark greedy verifier cannot sample a different distribution.
            // Non-neutral sampling uses a single target row, with both caches
            // still maintained so the next request can use DSpark again.
            bool spec=draft&&r.greedy()&&!r.ignore_eos;
            int anchor=-1;if(!stopped&&r.limit>0)anchor=gpu_pick?first_pick:(r.greedy()?argmax(logits):native::sample(logits,r,history,rng));
            while(!stopped&&generated<r.limit&&anchor>=0){
                if(input.stop()){finish="stop";break;}
                if(eos(anchor)||generated+1==r.limit){emit(anchor);if(eos(anchor))finish="stop";break;}
                if(!spec){
                    emit(anchor);if(held()){finish="hold";break;}if(input.stop()){finish="stop";break;}
                    auto f=target.forward({anchor},true,true,gpu_pick);if(draft)draft->inject(f.features);prefix.push_back(anchor);assert_prefix();
                    anchor=gpu_pick?f.greedy[0]:(r.greedy()?argmax(f.logits[0]):native::sample(f.logits[0],r,history,rng));continue;
                }
                int count=std::min(draft_max,r.limit-generated-1);
                auto started=RunClock::now();auto proposed=draft->propose(anchor,count,p_min);draft_ms+=native::millis(started);offered+=proposed.size();
                int old=target.pos();started=RunClock::now();
                auto verified=verify_target(target,m,anchor,proposed,gpu_pick,options.verify_mode,audit);
                verify_ms+=native::millis(started);auto& f=verified.forward;auto& v=verified.verdict;
                if(trace)std::cerr<<"native DRAFT anchor="<<anchor<<" offered="<<proposed.size()<<" accepted="<<v.accepted<<'\n';
                size_t keep=0;
                for(int id:v.output){
                    if(input.stop()){finish="stop";stopped=true;break;}
                    emit(id);++keep;if(eos(id)){finish="stop";stopped=true;break;}if(held()){finish="hold";stopped=true;break;}
                    if(generated>=r.limit)break;
                }
                if(keep)accepted+=keep-1;
                target.rollback(old+int(keep));if(keep){f.features.resize(keep);started=RunClock::now();draft->inject(f.features);inject_ms+=native::millis(started);prefix.insert(prefix.end(),v.output.begin(),v.output.begin()+keep);}
                assert_prefix();anchor=v.next;
            }
            double tg_ms=native::millis(decode_start);
            if(!r.checkpoint)rollback(0);
            std::cout<<"DONE "<<generated<<' '<<r.ids.size()<<' '<<pp_ms<<' '<<tg_ms<<' '<<finish<<' '<<accepted<<' '<<offered<<' '<<reused<<'\n'<<std::flush;
            mv.stats();std::cerr<<"native_request prompt_read="<<read-reused<<" reused="<<reused<<" generated="<<generated<<" decode_tps="<<(tg_ms>0?generated*1000/tg_ms:0)<<" cached_tokens="<<prefix.size()<<" finish="<<finish<<" pp_ms="<<pp_ms<<" tg_ms="<<tg_ms<<" draft_offered="<<offered<<" draft_accepted="<<accepted<<" draft_ms="<<draft_ms<<" verify_ms="<<verify_ms<<" inject_ms="<<inject_ms<<" verify_mode="<<options.verify_mode<<" audit_rows="<<audit.rows<<" audit_mismatches="<<audit.mismatches<<" audit_max_abs="<<audit.max_abs<<'\n';
        }catch(const std::exception& e){native::err(std::string("fatal native inference: ")+e.what());return 1;}
    }
    return 0;
}
} // namespace strata::minicpm5
