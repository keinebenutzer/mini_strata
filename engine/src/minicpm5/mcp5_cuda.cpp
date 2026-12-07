#include "mcp5_cuda.hpp"
#include "mcp5_cuda_api.hpp"
#include "mcp5_fast_cpu.hpp"
#include "mcp5_worker.hpp"
#include "mcp5_cache_policy.hpp"
#include <chrono>
#include <sstream>
#include <array>
#include <map>
#include <mutex>
#ifdef MCP5_STRATA_MMVQ
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/iq_kernels.hpp"
#endif
#include <iostream>
#include <unordered_map>

namespace strata::minicpm5 {
namespace {
constexpr size_t MiB=1048576;
void check_cuda(cudaError_t code, const char* action) {
    if(code!=cudaSuccess)throw std::runtime_error(std::string("MiniCPM5 CUDA ")+action+": "+cudaGetErrorString(code));
}
struct Buffer {
    void* ptr=nullptr; size_t size=0; bool owner=true;
    Buffer()=default;
    explicit Buffer(size_t n) { allocate(n); }
    Buffer(void* view,size_t n):ptr(view),size(n),owner(false){}
    ~Buffer(){if(ptr&&owner)cudaFree(ptr);}
    Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete;
    Buffer(Buffer&& b) noexcept:ptr(b.ptr),size(b.size),owner(b.owner){b.ptr=nullptr;b.size=0;}
    Buffer& operator=(Buffer&& b) noexcept {if(this!=&b){if(ptr&&owner)cudaFree(ptr);ptr=b.ptr;size=b.size;owner=b.owner;b.ptr=nullptr;b.size=0;}return *this;}
    void allocate(size_t n){require(!ptr&&n>0,"invalid CUDA allocation");check_cuda(cudaMalloc(&ptr,n),"allocate");size=n;}
    float* f() const { return static_cast<float*>(ptr); }
    uint8_t* b() const { return static_cast<uint8_t*>(ptr); }
};
struct Pinned {
    float* ptr=nullptr; size_t elements=0;
    Pinned()=default;Pinned(const Pinned&)=delete;Pinned& operator=(const Pinned&)=delete;
    ~Pinned(){if(ptr)cudaFreeHost(ptr);}
    void allocate(size_t n){require(!ptr&&n>0,"invalid pinned allocation");void* p=nullptr;check_cuda(cudaMallocHost(&p,n*sizeof(float)),"allocate pinned staging");ptr=static_cast<float*>(p);elements=n;}
};
struct PinnedJobs {
    cuda_detail::GroupedGemv* ptr=nullptr; size_t count=0;
    PinnedJobs()=default;PinnedJobs(const PinnedJobs&)=delete;PinnedJobs& operator=(const PinnedJobs&)=delete;
    ~PinnedJobs(){if(ptr)cudaFreeHost(ptr);}
    void allocate(size_t n){void* p=nullptr;check_cuda(cudaMallocHost(&p,n*sizeof(cuda_detail::GroupedGemv)),"allocate grouped descriptors");ptr=static_cast<cuda_detail::GroupedGemv*>(p);std::uninitialized_default_construct_n(ptr,n);count=n;}
};
template<class T> struct PinnedArray {
    T* ptr=nullptr; size_t count=0;
    PinnedArray()=default;PinnedArray(const PinnedArray&)=delete;PinnedArray& operator=(const PinnedArray&)=delete;
    ~PinnedArray(){if(ptr)cudaFreeHost(ptr);}
    void allocate(size_t n){void* p=nullptr;check_cuda(cudaMallocHost(&p,n*sizeof(T)),"allocate resident mailbox");ptr=static_cast<T*>(p);count=n;std::uninitialized_default_construct_n(ptr,n);}
};
struct Context {
    cudaStream_t stream=nullptr;
    size_t reserve=0;
    Context(int device,int headroom) : reserve(size_t(headroom)*MiB) {
        check_cuda(cudaSetDevice(device),"select device");
        check_cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create stream");
    }
    ~Context(){if(stream)cudaStreamDestroy(stream);}
    void sync() const {check_cuda(cudaGetLastError(),"kernel launch");check_cuda(cudaStreamSynchronize(stream),"synchronize");}
    size_t available() const {size_t f=0,t=0;check_cuda(cudaMemGetInfo(&f,&t),"memory info");return f>reserve?f-reserve:0;}
    void allocate(Buffer& b,size_t n) const {
        const size_t a=available();
        if(n>a){std::ostringstream o;o<<"insufficient CUDA memory: requested_mib="<<double(n)/MiB
            <<" available_after_reserve_mib="<<double(a)/MiB<<" reserve_mib="<<double(reserve)/MiB;require(false,o.str());}
        b.allocate(n);
    }
    void put(void* dst,const void* src,size_t n) const {check_cuda(cudaMemcpyAsync(dst,src,n,cudaMemcpyHostToDevice,stream),"H2D");}
    void get(void* dst,const void* src,size_t n) const {check_cuda(cudaMemcpyAsync(dst,src,n,cudaMemcpyDeviceToHost,stream),"D2H");}
};
std::vector<float> flatten(const Batch& rows,int width) {
    std::vector<float> x; x.reserve(rows.size()*size_t(width));
    for(const auto& r:rows){require(r.size()==size_t(width),"CUDA batch row shape mismatch");x.insert(x.end(),r.begin(),r.end());}return x;
}
Batch unflatten(const std::vector<float>& x,int width,int batch) {
    Batch y; y.reserve(batch);for(int i=0;i<batch;++i)y.emplace_back(x.begin()+size_t(i)*width,x.begin()+size_t(i+1)*width);return y;
}
#ifdef MCP5_STRATA_MMVQ
// The second stream is the CPU mailbox branch. Graph-captured host functions
// may use the worker pool, but must never invoke any CUDA runtime API.
struct MailboxStream {
    cudaStream_t stream=nullptr;
    std::vector<cudaEvent_t> route,done;
    void init(int layers){
        check_cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create CPU mailbox stream");
        route.resize(layers);done.resize(layers);
        for(int i=0;i<layers;++i){
            check_cuda(cudaEventCreateWithFlags(&route[i],cudaEventDisableTiming),"create mailbox route event");
            check_cuda(cudaEventCreateWithFlags(&done[i],cudaEventDisableTiming),"create mailbox done event");
        }
    }
    ~MailboxStream(){if(stream)cudaStreamSynchronize(stream);for(auto e:route)if(e)cudaEventDestroy(e);for(auto e:done)if(e)cudaEventDestroy(e);if(stream)cudaStreamDestroy(stream);}
};
struct CapturedGraph {
    cudaGraphExec_t exec=nullptr;
    CapturedGraph()=default;CapturedGraph(const CapturedGraph&)=delete;CapturedGraph& operator=(const CapturedGraph&)=delete;
    ~CapturedGraph(){if(exec)cudaGraphExecDestroy(exec);}
};
#endif
class CudaCache final : public Cache {
public:
    CudaCache(std::shared_ptr<Context> c,const Geometry& g,int cap,const std::string& fmt,int tile):Cache(g,cap),c_(std::move(c)),format_(fmt),tile_(tile) {
        if(fmt=="f32")encoding_=0;else if(fmt=="f16")encoding_=1;else if(fmt=="q4_0")encoding_=2;else require(false,"invalid CUDA KV type");
        require(encoding_!=2 || g.kvdim()%32==0,"Q4_0 KV width must be divisible by 32");
        row_=encoding_==0?size_t(g.kvdim())*4:encoding_==1?size_t(g.kvdim())*2:size_t(g.kvdim()/32)*18;
        const size_t bytes=size_t(g.layers)*cap*row_;
        c_->allocate(k_,bytes);c_->allocate(v_,bytes);
        c_->allocate(input_,size_t(8)*std::max(g.qdim(),g.kvdim())*sizeof(float));
        c_->allocate(output_,size_t(8)*g.qdim()*sizeof(float));
        const size_t scratch_floats=tile_?cuda_detail::split_attention_floats(cap,8,g.heads,g.head_dim,tile_):size_t(8)*g.heads*cap;
        c_->allocate(scores_,scratch_floats*sizeof(float));
    }
    const char* name() const override {return format_.c_str();}
    size_t attention_workspace_bytes()const{return scores_.size;}
    size_t allocated_bytes()const override{return k_.size+v_.size+input_.size+output_.size+scores_.size;}
    void write(int layer,int start,const Batch& keys,const Batch& values) override {
        check(layer,start,keys.size());require(keys.size()==values.size(),"CUDA KV batch mismatch");
        auto x=flatten(keys,g.kvdim()), y=flatten(values,g.kvdim());
        size_t offset=(size_t(layer)*capacity+start)*row_;
        c_->put(input_.ptr,x.data(),x.size()*sizeof(float));cuda_detail::kv_store(encoding_,input_.f(),k_.b()+offset,int(x.size()),c_->stream);
        c_->put(input_.ptr,y.data(),y.size()*sizeof(float));cuda_detail::kv_store(encoding_,input_.f(),v_.b()+offset,int(y.size()),c_->stream);
        c_->sync();
    }
    Batch attend(int layer,int start,const Batch& q,bool noncausal) override {
        check(layer,start,q.size());auto x=flatten(q,g.qdim());std::vector<float> y(x.size());
        size_t offset=size_t(layer)*capacity*row_;
        c_->put(input_.ptr,x.data(),x.size()*sizeof(float));
        attend_impl(offset,start,int(q.size()),noncausal,nullptr,start+int(q.size()),input_.f(),output_.f());
        c_->get(y.data(),output_.ptr,y.size()*sizeof(float));c_->sync();return unflatten(y,g.qdim(),int(q.size()));
    }
    void write_device(int layer,int start,const float* k,const float* v,int n){
        check(layer,start,n);size_t offset=(size_t(layer)*capacity+start)*row_;
        cuda_detail::kv_store(encoding_,k,k_.b()+offset,n*g.kvdim(),c_->stream);
        cuda_detail::kv_store(encoding_,v,v_.b()+offset,n*g.kvdim(),c_->stream);
    }
    void attend_device(int layer,int start,const float* q,float* y,int n,bool noncausal){
        check(layer,start,n);size_t offset=size_t(layer)*capacity*row_;
        attend_impl(offset,start,n,noncausal,nullptr,start+n,q,y);
    }
    void write_at(int layer,const int32_t* pos,const float* k,const float* v,int n){
        const size_t offset=size_t(layer)*capacity*row_;
        cuda_detail::kv_store_at(encoding_,k,k_.b()+offset,g.kvdim(),n,pos,c_->stream);
        cuda_detail::kv_store_at(encoding_,v,v_.b()+offset,g.kvdim(),n,pos,c_->stream);
    }
    void attend_at(int layer,const int32_t* pos,const float* q,float* y,int n,int bucket){
        require(bucket<=capacity,"graph attention bucket exceeds KV capacity");
        const size_t offset=size_t(layer)*capacity*row_;
        attend_impl(offset,0,n,false,pos,bucket,q,y);
    }
private:
    void attend_impl(size_t offset,int start,int n,bool noncausal,const int32_t* pos,int bucket,const float* q,float* y){
        if(tile_){
            cuda_detail::attend_split(encoding_,k_.b()+offset,v_.b()+offset,g.kvdim(),g.head_dim,g.heads,g.kv_heads,
                start,n,noncausal,pos,bucket,tile_,q,scores_.f(),y,c_->stream);
        }else if(pos){
            cuda_detail::attend_at(encoding_,k_.b()+offset,v_.b()+offset,g.kvdim(),g.head_dim,g.heads,g.kv_heads,pos,n,bucket,q,scores_.f(),y,c_->stream);
        }else{
            cuda_detail::attend(encoding_,k_.b()+offset,v_.b()+offset,g.kvdim(),g.head_dim,g.heads,g.kv_heads,start,n,noncausal,q,scores_.f(),y,c_->stream);
        }
    }
    std::shared_ptr<Context> c_;std::string format_;int encoding_=0;size_t row_=0;int tile_=0;
    Buffer k_,v_,input_,output_,scores_;
};
class CudaMatvec final : public BatchMatvec {
    struct Group {size_t cap=0,used=0,bytes_per_expert=0;int layer=-1;std::vector<uint64_t> frequency;
#ifdef MCP5_STRATA_MMVQ
        kernels::NativeExpertLayout layout;
#endif
    };
public:
    CudaMatvec(std::shared_ptr<Context> c,const Model& m,const DraftModel* d,int threads,const CudaOptions& options)
        : BatchMatvec(threads),c_(std::move(c)),cpu_(threads,options.fast_cpu),worker_cpu_(1,options.fast_cpu,options.perf?options.cpu_x4:0),mmvq_(options.mmvq),perf_(options.perf),warp_(options.warp_gemv),kquant_(options.kquant_gemv),stage4_(options.stage4),stage5_(options.stage5) {
        require(!stage5_||stage4_,"--stage5 1 requires --stage4 1 and --perf 1");
        require(!stage5_||(m.g.experts<=512&&m.g.shared<=1&&m.g.topk<=32),"resident path requires <=512 experts, topk<=32, at most one shared expert");
        require(!stage4_||perf_,"--stage4 1 requires --perf 1");
        grouped_=stage4_&&!mmvq_&&!kquant_&&!warp_;
        require(!(mmvq_&&kquant_),"--mmvq and --kquant-gemv are mutually exclusive");
#ifndef MCP5_STRATA_MMVQ
        require(!mmvq_,"--mmvq requires integrated Strata CUDA kernels build");
#endif
#ifdef MCP5_STRATA_MMVQ
        native_group_=stage5_&&mmvq_&&options.native_experts;
        if(native_group_)for(int l=m.g.dense_layers;l<m.g.layers;++l){
            const auto& f=m.layer[l].routed;
            // Only raw GGUF K-quant layouts here; no NVFP4 tails or repacks.
            if(f.gate.type!=f.up.type||f.gate.type<12||f.gate.type>14||f.down.type<12||f.down.type>14||
               !kernels::native_expert_supported(int(f.gate.type),int(f.down.type),f.gate.in,f.gate.out))native_group_=false;
        }
#endif
        tc_min_rows_=options.tc_min_rows;greedy_gpu_=options.greedy_gpu;frequency_=options.cache_frequency;
        require(!(tc_min_rows_||greedy_gpu_||frequency_)||(stage5_&&mmvq_&&native_group_),"Stage 7 requires stage5, native MMVQ and supported native expert layouts");
        graph_enabled_=options.stage5_graph;
        require(!graph_enabled_||native_group_,"--stage5-graph 1 needs stage5, native MMVQ, and supported Strata grouped expert layouts");
        // The embedding/Markov input rows are read directly from the mapped host
        // file; the output head is shared and only stored once on the GPU.
        int maxi=1,maxo=1,maxff=1,maxproj=1,max_routed_ff=1;
        auto dimensions=[&](const Tensor& t){if(t.present()){maxi=std::max(maxi,t.in);maxo=std::max(maxo,t.out);}};
        auto permanent=[&](const Tensor& t){if(t.present()){dimensions(t);load(t);}};
        auto ff=[&](const Ffn& f,bool routed){if(f.gate.present())maxff=std::max(maxff,f.gate.out);if(routed){if(f.gate.present())max_routed_ff=std::max(max_routed_ff,f.gate.out);dimensions(f.gate);dimensions(f.up);dimensions(f.down);}else{permanent(f.gate);permanent(f.up);permanent(f.down);}};
        permanent(m.output);
        for(const auto& l:m.layer){if(l.shared.gate.present())max_routed_ff=std::max(max_routed_ff,l.shared.gate.out);maxproj=std::max(maxproj,l.q.out+l.k.out+l.v.out+l.gate.out);permanent(l.q);permanent(l.k);permanent(l.v);permanent(l.gate);permanent(l.o);permanent(l.router);ff(l.dense,false);ff(l.shared,false);ff(l.routed,true);}
        if(d){permanent(d->fc);permanent(d->markov2);permanent(d->conf);for(const auto& l:d->layer){maxproj=std::max(maxproj,l.q.out+l.k.out+l.v.out);permanent(l.q);permanent(l.k);permanent(l.v);permanent(l.o);ff(l.ffn,false);}}
        c_->allocate(input_,size_t(8)*maxi*sizeof(float));c_->allocate(output_,size_t(8)*maxo*sizeof(float));
#ifdef MCP5_STRATA_MMVQ
        if(mmvq_)kernels::native_mmvq_set_multi_exact(true);
#endif
        if(mmvq_||kquant_)c_->allocate(q8_,size_t(8)*((maxi+31)/32)*36);
        if(perf_){
            c_->allocate(gate_,size_t(8)*maxff*sizeof(float));c_->allocate(up_,size_t(8)*maxff*sizeof(float));
            c_->allocate(q_,size_t(8)*m.g.qdim()*sizeof(float));c_->allocate(k_,size_t(8)*m.g.kvdim()*sizeof(float));
            c_->allocate(v_,size_t(8)*m.g.kvdim()*sizeof(float));c_->allocate(attn_gate_,q_.size);c_->allocate(attn_y_,q_.size);
            // Every routed token has exactly topk contributions. Distinct slots
            // retain the input and result of every in-flight GPU group until sync.
            const size_t grouped=size_t(8)*(m.g.topk+(stage4_&&m.g.shared?1:0))*m.g.hidden;
            host_in_.allocate(std::max(size_t(8)*maxi,grouped));
            host_out_.allocate(std::max({size_t(8)*maxo,size_t(8)*maxproj,grouped,
                                         stage4_?size_t(8)*(2*m.g.hidden+m.g.experts):size_t(0)}));
            worker_count_=options.expert_workers>0?options.expert_workers:std::max(1,threads-1);
            workers_=std::make_unique<ExpertWorkers>(worker_count_);
            std::cerr<<"cuda_perf=1 expert_workers="<<worker_count_<<" warp_gemv="<<warp_<<" kquant_gemv="<<kquant_
                     <<" extra_device_scratch_mib="<<double(gate_.size+up_.size+q_.size+k_.size+v_.size+attn_gate_.size+attn_y_.size)/MiB
                     <<" pinned_staging_mib="<<double((host_in_.elements+host_out_.elements)*sizeof(float))/MiB<<'\n';
        }
        if(stage4_){
            const size_t hidden=size_t(8)*m.g.hidden;
            c_->allocate(hidden_,hidden*sizeof(float));
            c_->allocate(norm_weights_,size_t(m.g.layers)*2*m.g.hidden*sizeof(float));
            for(int i=0;i<m.g.layers;++i){
                c_->put(norm_weights_.f()+size_t(2*i)*m.g.hidden,m.layer[i].attn_norm.data(),size_t(m.g.hidden)*sizeof(float));
                c_->put(norm_weights_.f()+size_t(2*i+1)*m.g.hidden,m.layer[i].ffn_norm.data(),size_t(m.g.hidden)*sizeof(float));
            }
            c_->sync();
            const size_t rows=size_t(8)*(m.g.topk+(m.g.shared?1:0));
            if((grouped_||stage5_)&&rows){
                c_->allocate(group_in_,rows*m.g.hidden*sizeof(float));c_->allocate(group_out_,rows*m.g.hidden*sizeof(float));
            }
            if(grouped_&&rows){
                c_->allocate(group_gate_,rows*max_routed_ff*sizeof(float));c_->allocate(group_up_,group_gate_.size);
                c_->allocate(group_jobs_,2*rows*sizeof(cuda_detail::GroupedGemv));
                group_host_.allocate(3*rows);
            }
            std::cerr<<"cuda_stage4=1 grouped_experts="<<grouped_<<" cpu_x4="<<options.cpu_x4
                     <<" stage4_device_scratch_mib="<<double(hidden_.size+norm_weights_.size+group_in_.size+group_out_.size+group_gate_.size+group_up_.size+group_jobs_.size)/MiB<<'\n';
        }
        if(stage5_){
            const size_t width=m.g.hidden,slots=size_t(8)*(m.g.topk+(m.g.shared?1:0));
            c_->allocate(resident_z_,size_t(8)*width*sizeof(float));
            c_->allocate(resident_parts_,slots*width*sizeof(float));
            c_->allocate(resident_cpu_,slots*width*sizeof(float));
            c_->allocate(resident_routes_,size_t(8)*m.g.topk*sizeof(cuda_detail::DeviceRoute));
            c_->allocate(resident_bias_,size_t(m.g.layers)*m.g.experts*sizeof(float));
            c_->allocate(resident_gpu_slots_,slots*sizeof(int32_t));c_->allocate(resident_cpu_slots_,slots*sizeof(int32_t));
            mailbox_z_.allocate(size_t(8)*width);mailbox_cpu_.allocate(slots*width);
            mailbox_routes_.allocate(size_t(8)*m.g.topk);mailbox_gpu_slots_.allocate(slots);mailbox_cpu_slots_.allocate(slots);
            for(int l=m.g.dense_layers;l<m.g.layers;++l)c_->put(resident_bias_.f()+size_t(l)*m.g.experts,m.layer[l].router_bias.data(),size_t(m.g.experts)*sizeof(float));
            c_->sync();
            std::cerr<<"cuda_stage5=1 resident_hidden=1 device_router=1 device_reduce=1 pinned_mailbox=1 full_graph="<<graph_enabled_<<" native_mmvq="<<mmvq_
                     <<" resident_extra_mib="<<double(resident_z_.size+resident_parts_.size+resident_cpu_.size+resident_routes_.size+resident_bias_.size+resident_gpu_slots_.size+resident_cpu_slots_.size)/MiB<<'\n';
        }
#ifdef MCP5_STRATA_MMVQ
        if(greedy_gpu_){
            const size_t scratch=kernels::argmax_rows_scratch_bytes(8);
            require(scratch>0,"native GPU argmax unavailable in this build");
            c_->allocate(greedy_scratch_,scratch);c_->allocate(greedy_ids_,8*sizeof(int32_t));
            c_->allocate(greedy_flags_,size_t(8)*kernels::kNonfiniteBlocks*sizeof(uint32_t));
            greedy_host_.allocate(8);flags_host_.allocate(size_t(8)*kernels::kNonfiniteBlocks);
            check_cuda(cudaMemsetAsync(greedy_scratch_.ptr,0,scratch,c_->stream),"initialize GPU argmax scratch");
            if(d)c_->allocate(draft_logits_,size_t(8)*m.g.vocab*sizeof(float));
            c_->sync();
        }
        if(native_group_){
            const size_t entries=size_t(8)*m.g.topk;
            native_table_stride_=m.g.experts;native_table_host_.assign(size_t(m.g.layers)*m.g.experts,0);
            c_->allocate(native_table_,native_table_host_.size()*sizeof(unsigned long long));
            c_->put(native_table_.ptr,native_table_host_.data(),native_table_.size);
            c_->allocate(native_ptr_,entries*sizeof(unsigned long long));c_->allocate(native_starts_,(entries+1)*sizeof(int32_t));
            c_->allocate(native_counts_,sizeof(int32_t));c_->allocate(native_dst_,entries*sizeof(int32_t));c_->allocate(native_tok_,entries*sizeof(int32_t));
            c_->allocate(native_scratch_,kernels::native_expert_scratch_bytes(entries,max_routed_ff));
            c_->allocate(native_pos_,sizeof(int32_t));position_host_.allocate(1);
            if(d)native_taps_=d->taps;
            if(!native_taps_.empty())native_features_.allocate(size_t(8)*m.g.hidden*native_taps_.size());
            mailbox_stream_.init(m.g.layers);
            native_tasks_.reserve(size_t(m.g.layers)*8);
            for(int n=1;n<=8;++n)for(int l=0;l<m.g.layers;++l)native_tasks_.push_back({this,&m.layer[l],&m.g,l,n});
            c_->sync();
            std::cerr<<"strata_native_grouped=1 hybrid_mailbox_stream=1 target_graph="<<graph_enabled_
                     <<" native_extra_mib="<<double(native_table_.size+native_ptr_.size+native_starts_.size+native_counts_.size+native_dst_.size+native_tok_.size+native_scratch_.size+native_pos_.size)/MiB<<'\n';
        }
#endif
        permanent_bytes_=resident_bytes_;
        // Static per-layer capacity avoids spending the entire budget in the first
        // few layers. Populate on the committed prompt, freeze before verification.
        // No PCIe streaming of cache misses during decode.
        size_t budget=std::min(size_t(options.expert_mib)*MiB,c_->available());
        const int n=m.g.layers-m.g.dense_layers;
        for(int li=0;li<m.g.layers;++li){const auto& l=m.layer[li];if(!l.routed.gate.present())continue;
            size_t cost=l.routed.gate.matrix_bytes()+l.routed.up.matrix_bytes()+l.routed.down.matrix_bytes();
            Group g;g.layer=li;
#ifdef MCP5_STRATA_MMVQ
            if(native_group_){g.layout=kernels::native_expert_layout(int(l.routed.gate.type),int(l.routed.down.type),l.routed.gate.in,l.routed.gate.out);
                require(g.layout.up_off==l.routed.gate.matrix_bytes()&&g.layout.down_off==l.routed.gate.matrix_bytes()+l.routed.up.matrix_bytes()&&g.layout.bytes==cost,"native blob layout differs from GGUF matrix sizes");}
#endif
            g.bytes_per_expert=cost;g.cap=std::min(size_t(m.g.experts),budget/size_t(n)/cost);
            if(frequency_){g.frequency.assign(m.g.experts,0);frequency_layers_.push_back(&l.routed);}
            planned_bytes_+=g.cap*cost;groups_.emplace(l.routed.gate.data,std::move(g));
        }
        if(tc_min_rows_||greedy_gpu_||frequency_)std::cerr<<"cuda_stage7=1 tc_min_rows="<<tc_min_rows_<<" gpu_greedy="<<greedy_gpu_
            <<" cache_frequency="<<frequency_<<"\n";
        std::cerr<<"cuda_permanent_mib="<<double(permanent_bytes_)/MiB<<" expert_cache_requested_mib="<<options.expert_mib
                 <<" expert_cache_planned_mib="<<double(planned_bytes_)/MiB<<" reserve_mib="<<options.headroom_mib<<'\n';
    }
    ~CudaMatvec() override {
        if(perf_&&c_){try{c_->sync();}catch(...){}}
#ifdef MCP5_STRATA_MMVQ
        if(mailbox_stream_.stream)cudaStreamSynchronize(mailbox_stream_.stream);
        graphs_.clear(); // graph nodes hold scratch, weights and callback addresses
#endif
    }
    const char* name()const override{if(kquant_)return perf_?"cuda-hybrid-perf-kquant":"cuda-hybrid-kquant";return perf_?(mmvq_?"cuda-hybrid-perf-mmvq":"cuda-hybrid-perf-f32-dot"):(mmvq_?"cuda-hybrid-mmvq":"cuda-hybrid-f32-dot");}
    Vec mul(const Tensor& w,const Vec& x)override{return mul_batch(w,Batch{x})[0];}
    Batch mul_batch(const Tensor& w,const Batch& x)override {
        auto it=weights_.find(w.data);
        if(it==weights_.end())return cpu_.mul_batch(w,x);
        require(w.experts==1&&x.size()>0&&x.size()<=8,"invalid CUDA matrix batch");
        if(perf_){
            stage(x,w.in,host_in_,0);c_->put(input_.ptr,host_in_.ptr,x.size()*w.in*sizeof(float));
            launch(w,it->second,input_.f(),output_.f(),int(x.size()));
            c_->get(host_out_.ptr,output_.ptr,x.size()*w.out*sizeof(float));wait_gpu();
            return read(host_out_,0,w.out,int(x.size()));
        }
        const auto flat=flatten(x,w.in);std::vector<float> out(x.size()*size_t(w.out));
        require(flat.size()*sizeof(float)<=input_.size&&out.size()*sizeof(float)<=output_.size,"CUDA matrix scratch too small");
        c_->put(input_.ptr,flat.data(),flat.size()*sizeof(float));
        launch(w,it->second,input_.f(),output_.f(),int(x.size()));
        c_->get(out.data(),output_.ptr,out.size()*sizeof(float));wait_gpu();return unflatten(out,w.out,int(x.size()));
    }
    std::vector<int> greedy_head(const Tensor& w,const Batch& x) override {
#ifdef MCP5_STRATA_MMVQ
        if(greedy_gpu_&&resident(w)){
            stage(x,w.in,host_in_,0);c_->put(input_.ptr,host_in_.ptr,x.size()*w.in*sizeof(float));
            launch(w,weights_.at(w.data),input_.f(),output_.f(),int(x.size()));
            return device_picks(output_.f(),int(x.size()),w.out);
        }
#endif
        return BatchMatvec::greedy_head(w,x);
    }
    bool draft_begin_logits(const Tensor& w,const Batch& x) override {
#ifdef MCP5_STRATA_MMVQ
        if(greedy_gpu_&&draft_logits_.ptr&&resident(w)){
            require(size_t(w.out)*x.size()*sizeof(float)<=draft_logits_.size,"draft logits scratch overflow");
            stage(x,w.in,host_in_,0);c_->put(input_.ptr,host_in_.ptr,x.size()*w.in*sizeof(float));
            launch(w,weights_.at(w.data),input_.f(),draft_logits_.f(),int(x.size()));
            // host_in_ is reused by confidence/Markov projections. Drain the
            // upload before returning ownership of that staging buffer.
            wait_gpu();draft_rows_=int(x.size());draft_vocab_=w.out;return true;
        }
#else
        (void)w;(void)x;
#endif
        return false;
    }
    int draft_pick(const Tensor& markov,const Vec& context,int row,int vocab) override {
#ifdef MCP5_STRATA_MMVQ
        require(greedy_gpu_&&draft_logits_.ptr&&row>=0&&row<draft_rows_&&vocab==draft_vocab_&&markov.out==vocab&&resident(markov),"invalid resident draft head");
        stage(Batch{context},markov.in,host_in_,0);c_->put(input_.ptr,host_in_.ptr,size_t(markov.in)*sizeof(float));
        launch(markov,weights_.at(markov.data),input_.f(),output_.f(),1);
        float* logits=draft_logits_.f()+size_t(row)*vocab;
        cuda_detail::residual_add(logits,output_.f(),vocab,c_->stream);
        return device_picks(logits,1,vocab)[0];
#else
        return BatchMatvec::draft_pick(markov,context,row,vocab);
#endif
    }
    std::vector<Batch> project(const std::vector<Tensor>& ws,const Batch& x) override {
        if(!perf_||ws.empty())return BatchMatvec::project(ws,x);
        for(const auto& w:ws)if(!resident(w)||w.in!=ws.front().in)return BatchMatvec::project(ws,x);
        require(!x.empty()&&x.size()<=8,"invalid CUDA projection batch");
        size_t offset=0;for(const auto& w:ws)offset+=x.size()*w.out;
        require(offset<=host_out_.elements,"projection staging too small");
        stage(x,ws.front().in,host_in_,0);
        c_->put(input_.ptr,host_in_.ptr,x.size()*ws.front().in*sizeof(float));
        offset=0;bool activation_prepared=false;
        for(const auto& w:ws){
            launch(w,weights_.at(w.data),input_.f(),output_.f(),int(x.size()),&activation_prepared);
            c_->get(host_out_.ptr+offset,output_.ptr,x.size()*w.out*sizeof(float));offset+=x.size()*w.out;
        }
        wait_gpu();++project_groups_;
        std::vector<Batch> result;offset=0;
        for(const auto& w:ws){result.push_back(read(host_out_,offset,w.out,int(x.size())));offset+=x.size()*w.out;}
        return result;
    }
    Batch target_attention(const Layer& w,const Geometry& g,Cache& cache,int layer,int start,const Batch& x) override {
        auto* kv=dynamic_cast<CudaCache*>(&cache);
        if(!perf_||!kv||!resident(w.q)||!resident(w.k)||!resident(w.v)||!resident(w.gate)||!resident(w.o))
            return BatchMatvec::target_attention(w,g,cache,layer,start,x);
        stage(x,g.hidden,host_in_,0);const int n=int(x.size());
        c_->put(input_.ptr,host_in_.ptr,size_t(n)*g.hidden*sizeof(float));
        attention_device(w,g,*kv,layer,start,n);
        c_->get(host_out_.ptr,output_.ptr,size_t(n)*g.hidden*sizeof(float));wait_gpu();++attn_groups_;
        return read(host_out_,0,g.hidden,n);
    }
    void prepare_layer(const Layer& w,const Geometry& g,Cache& cache,int layer,int start,
                       Batch& h,Batch& z,Batch& rlog) override {
        auto* kv=dynamic_cast<CudaCache*>(&cache);
        if(!stage4_||!kv||layer<g.dense_layers||!resident(w.q)||!resident(w.k)||!resident(w.v)||!resident(w.gate)||!resident(w.o)||!resident(w.router)){
            BatchMatvec::prepare_layer(w,g,cache,layer,start,h,z,rlog);return;
        }
        const int n=int(h.size());const size_t count=size_t(n)*g.hidden;
        require(2*count+size_t(n)*w.router.out<=host_out_.elements,"stage4 layer staging too small");
        stage(h,g.hidden,host_in_,0);c_->put(hidden_.ptr,host_in_.ptr,count*sizeof(float));
        const float* norm=norm_weights_.f()+size_t(2*layer)*g.hidden;
        cuda_detail::rms_norm(hidden_.f(),norm,input_.f(),g.hidden,n,g.eps,c_->stream);
        attention_device(w,g,*kv,layer,start,n);
        cuda_detail::residual_add(hidden_.f(),output_.f(),int(count),c_->stream);
        cuda_detail::rms_norm(hidden_.f(),norm+g.hidden,input_.f(),g.hidden,n,g.eps,c_->stream);
        launch(w.router,weights_.at(w.router.data),input_.f(),output_.f(),n);
        c_->get(host_out_.ptr,hidden_.ptr,count*sizeof(float));
        c_->get(host_out_.ptr+count,input_.ptr,count*sizeof(float));
        c_->get(host_out_.ptr+2*count,output_.ptr,size_t(n)*w.router.out*sizeof(float));
        wait_gpu();++attn_groups_;++fused_layers_;
        h=read(host_out_,0,g.hidden,n);z=read(host_out_,count,g.hidden,n);rlog=read(host_out_,2*count,w.router.out,n);
    }
private:
    void attention_device(const Layer& w,const Geometry& g,CudaCache& kv,int layer,int start,int n,const int32_t* pos=nullptr,int bucket=0){
        bool activation_prepared=false;
        launch(w.q,weights_.at(w.q.data),input_.f(),q_.f(),n,&activation_prepared);
        launch(w.k,weights_.at(w.k.data),input_.f(),k_.f(),n,&activation_prepared);
        launch(w.v,weights_.at(w.v.data),input_.f(),v_.f(),n,&activation_prepared);
        launch(w.gate,weights_.at(w.gate.data),input_.f(),attn_gate_.f(),n,&activation_prepared);
        if(pos){
            cuda_detail::rope_at(q_.f(),g.heads,g.head_dim,g.rotary,pos,n,g.theta,g.rope_factor,c_->stream);
            cuda_detail::rope_at(k_.f(),g.kv_heads,g.head_dim,g.rotary,pos,n,g.theta,g.rope_factor,c_->stream);
            kv.write_at(layer,pos,k_.f(),v_.f(),n);kv.attend_at(layer,pos,q_.f(),attn_y_.f(),n,bucket);
        }else{
            cuda_detail::rope(q_.f(),g.heads,g.head_dim,g.rotary,start,n,g.theta,g.rope_factor,c_->stream);
            cuda_detail::rope(k_.f(),g.kv_heads,g.head_dim,g.rotary,start,n,g.theta,g.rope_factor,c_->stream);
            kv.write_device(layer,start,k_.f(),v_.f(),n);kv.attend_device(layer,start,q_.f(),attn_y_.f(),n,false);
        }
        cuda_detail::sigmoid_gate(attn_y_.f(),attn_gate_.f(),n*g.qdim(),c_->stream);
        launch(w.o,weights_.at(w.o.data),attn_y_.f(),output_.f(),n);
    }
public:
    bool resident_forward(const Model& m,Cache& cache,int start,Batch& h,const std::vector<int>& taps,Batch& features) override {
#ifdef MCP5_STRATA_MMVQ
        if(!native_group_||!frozen_)return false;
        auto* kv=dynamic_cast<CudaCache*>(&cache);require(kv&&taps==native_taps_,"native target cache/taps mismatch");
        const int n=int(h.size()),width=m.g.hidden;
        // Context buckets bound masked attention work and the number of graph
        // variants. A graph never changes the logical visibility of KV cells.
        int bucket=start+n;
        const bool capture=graph_enabled_&&graph_warmed_[n];
        if(capture){int b=64;while(b<bucket)b*=2;bucket=std::min(b,cache.capacity);}
        CapturedGraph* graph=nullptr;
        if(capture){
            const auto key=std::make_pair(n,bucket);auto found=graphs_.find(key);
            if(found==graphs_.end()){
                // Bound CUDA graph metadata / device memory for long contexts.
                if(graphs_.size()>=8)graphs_.erase(graphs_.begin());
                auto entry=std::make_unique<CapturedGraph>();cudaGraph_t raw=nullptr;
                check_cuda(cudaStreamBeginCapture(c_->stream,cudaStreamCaptureModeThreadLocal),"begin native hybrid graph capture");
                try{
                    native_body(m,*kv,n,bucket);
                    const auto e=cudaStreamEndCapture(c_->stream,&raw);
                    check_cuda(e,"end native hybrid graph capture");
                    require(raw!=nullptr,"empty native hybrid graph");
                    check_cuda(cudaGraphInstantiate(&entry->exec,raw,0),"instantiate native hybrid graph");
                    cudaGraphDestroy(raw);raw=nullptr;
                }catch(...){
                    if(!raw){cudaGraph_t abandoned=nullptr;cudaStreamEndCapture(c_->stream,&abandoned);if(abandoned)cudaGraphDestroy(abandoned);}
                    else cudaGraphDestroy(raw);
                    throw;
                }
                graph=entry.get();graphs_.emplace(key,std::move(entry));++graph_captures_;
                std::cerr<<"stage5_graph_captured batch="<<n<<" bucket="<<bucket<<'\n';
            }else{graph=found->second.get();++graph_reuses_;}
        }
        {std::lock_guard<std::mutex> lock(native_error_mu_);native_error_=nullptr;}
        stage(h,width,host_in_,0);position_host_.ptr[0]=start;
        c_->put(hidden_.ptr,host_in_.ptr,size_t(n)*width*sizeof(float));c_->put(native_pos_.ptr,position_host_.ptr,sizeof(int32_t));
        if(graph){check_cuda(cudaGraphLaunch(graph->exec,c_->stream),"launch native hybrid graph");++graph_launches_;}
        else{native_body(m,*kv,n,bucket);graph_warmed_[n]=true;}
        wait_gpu(); // the only main-stream wait for the full native target body
        {std::lock_guard<std::mutex> lock(native_error_mu_);if(native_error_)std::rethrow_exception(native_error_);}
        h=read(host_out_,0,width,n);
        for(const auto& row:h)for(float v:row)require(std::isfinite(v),"non-finite native hidden state");
        for(size_t t=0;t<taps.size();++t)for(int i=0;i<n;++i){const float* src=native_features_.ptr+(t*8+i)*width;
            std::copy(src,src+width,features[i].begin()+t*width);}
        resident_layers_+=m.g.layers;resident_reads_+=1+taps.size();resident_mailboxes_+=m.g.layers-m.g.dense_layers;
        ++native_forwards_;attn_groups_+=m.g.layers;ffn_groups_+=m.g.dense_layers;return true;
#else
        (void)m;(void)cache;(void)start;(void)h;(void)taps;(void)features;return false;
#endif
    }
    bool resident_begin(const Batch& h) override {
        if(!stage5_)return false;
        // Every successful target call ends with resident_read; on failure the
        // caller aborts, and the destructor drains the stream before freeing.
        const int width=int(h.front().size());stage(h,width,host_in_,0);
        c_->put(hidden_.ptr,host_in_.ptr,h.size()*size_t(width)*sizeof(float));
        return true;
    }
    Batch resident_read(int width,int n) override {
        c_->get(host_out_.ptr,hidden_.ptr,size_t(n)*width*sizeof(float));wait_gpu();++resident_reads_;
        auto h=read(host_out_,0,width,n);
        for(const auto& row:h)for(float v:row)require(std::isfinite(v),"non-finite resident hidden state");
        return h;
    }
    void resident_layer(const Layer& w,const Geometry& g,Cache& cache,int layer,int start,int n) override {
        auto* kv=dynamic_cast<CudaCache*>(&cache);require(kv!=nullptr,"resident target needs CUDA cache");
        const size_t count=size_t(n)*g.hidden;
        const float* norm=norm_weights_.f()+size_t(2*layer)*g.hidden;
        cuda_detail::rms_norm(hidden_.f(),norm,input_.f(),g.hidden,n,g.eps,c_->stream);
        attention_device(w,g,*kv,layer,start,n);
        cuda_detail::residual_add(hidden_.f(),output_.f(),int(count),c_->stream);
        cuda_detail::rms_norm(hidden_.f(),norm+g.hidden,resident_z_.f(),g.hidden,n,g.eps,c_->stream);
        ++resident_layers_;++attn_groups_;
        if(layer<g.dense_layers){
            device_ffn(w.dense.gate,w.dense.up,w.dense.down,resident_z_.f(),output_.f(),n);
            cuda_detail::residual_add(hidden_.f(),output_.f(),int(count),c_->stream);return;
        }
        launch(w.router,weights_.at(w.router.data),resident_z_.f(),output_.f(),n);
        auto* routes=static_cast<cuda_detail::DeviceRoute*>(resident_routes_.ptr);
        cuda_detail::route_sigmoid(output_.f(),resident_bias_.f()+size_t(layer)*g.experts,routes,g.experts,g.topk,n,g.route_norm,g.route_scale,c_->stream);
        // RustingStrata-inspired compact mailbox: only normalized activations
        // and selected routes cross to the host. GPU hidden states stay resident.
        // This revision uses one explicit stream wait, not GPU flag polling.
        c_->get(mailbox_z_.ptr,resident_z_.ptr,count*sizeof(float));
        c_->get(mailbox_routes_.ptr,routes,size_t(n)*g.topk*sizeof(*routes));
        wait_gpu();++resident_mailboxes_;
        resident_experts(w,g,n);
    }
    Batch ffn(const Ffn& f,const Batch& x,int expert=-1) override {
        if(!perf_)return BatchMatvec::ffn(f,x,expert);
        const auto a=expert<0?f.gate:f.gate.matrix(expert),b=expert<0?f.up:f.up.matrix(expert),d=expert<0?f.down:f.down.matrix(expert);
        if(!resident(a)||!resident(b)||!resident(d))return BatchMatvec::ffn(f,x,expert);
        stage(x,a.in,host_in_,0);enqueue_ffn(a,b,d,int(x.size()),0,0);wait_gpu();
        return read(host_out_,0,d.out,int(x.size()));
    }
    std::vector<Batch> experts(const Ffn& f,const std::vector<ExpertJob>& jobs) override {
        if(!perf_)return BatchMatvec::experts(f,jobs);
        return experts_impl(f,jobs,nullptr,nullptr);
    }
    std::vector<Batch> experts_shared(const Ffn& f,const std::vector<ExpertJob>& jobs,
                                      const Ffn& shared,const Batch& x) override {
        if(!stage4_||!resident(shared.gate)||!resident(shared.up)||!resident(shared.down))
            return BatchMatvec::experts_shared(f,jobs,shared,x);
        return experts_impl(f,jobs,&shared,&x);
    }
private:
    std::vector<Batch> experts_impl(const Ffn& f,const std::vector<ExpertJob>& jobs,
                                    const Ffn* shared,const Batch* shared_input) {
        struct GpuJob{size_t index,offset_in,offset_out;int n;Tensor a,b,d;};
        std::vector<GpuJob> gpu;std::vector<size_t> cpu;std::vector<Batch> result(jobs.size()+size_t(shared!=nullptr));
        size_t ii=0,oo=0;
        // Cache admission and classification happen on the inference thread,
        // before any async work. Weight map and input batches are then immutable.
        for(size_t i=0;i<jobs.size();++i){
            const auto& j=jobs[i];prepare_expert(f,j.id);
            auto a=f.gate.matrix(j.id),b=f.up.matrix(j.id),d=f.down.matrix(j.id);
            if(resident(a)&&resident(b)&&resident(d)){
                stage(j.input,a.in,host_in_,ii);
                require(oo+j.input.size()*d.out<=host_out_.elements,"expert output staging too small");
                gpu.push_back({i,ii,oo,int(j.input.size()),std::move(a),std::move(b),std::move(d)});
                ii+=j.input.size()*gpu.back().a.in;oo+=j.input.size()*gpu.back().d.out;
            }else cpu.push_back(i);
        }
        const size_t routed_gpu_count=gpu.size();
        if(shared){
            require(shared_input!=nullptr,"missing shared input");
            const auto& x=*shared_input;const auto& a=shared->gate;const auto& b=shared->up;const auto& d=shared->down;
            stage(x,a.in,host_in_,ii);
            require(oo+x.size()*d.out<=host_out_.elements,"shared output staging too small");
            gpu.push_back({jobs.size(),ii,oo,int(x.size()),a,b,d});ii+=x.size()*a.in;oo+=x.size()*d.out;
        }
        using Clock=std::chrono::steady_clock;const auto started=Clock::now();
        std::atomic<int64_t> last_cpu_ns{0};
        workers_->submit(cpu.size(),[&](size_t k){
            const size_t i=cpu[k];result[i]=worker_cpu_.ffn(f,jobs[i].input,jobs[i].id);
            const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-started).count();
            auto old=last_cpu_ns.load(std::memory_order_relaxed);
            while(old<ns&&!last_cpu_ns.compare_exchange_weak(old,ns,std::memory_order_relaxed)){}
        });
        try{
            if(grouped_&&!gpu.empty()){
                using D=cuda_detail::GroupedGemv;
                const size_t count=gpu.size();require(3*count<=group_host_.count,"group descriptor capacity exceeded");
                size_t mid=0;int max_gate=0,max_down=0;
                auto desc=[&](const Tensor& w,const float* x,float* y,int n){return D{weights_.at(w.data).ptr,x,y,w.row_bytes,w.type,w.in,w.out,n};};
                for(size_t i=0;i<count;++i){const auto& j=gpu[i];const int n=j.n;
                    const size_t len=size_t(n)*j.a.out;
                    require((mid+len)*sizeof(float)<=group_gate_.size,"group FFN scratch too small");
                    group_host_.ptr[2*i]=desc(j.a,group_in_.f()+j.offset_in,group_gate_.f()+mid,n);
                    group_host_.ptr[2*i+1]=desc(j.b,group_in_.f()+j.offset_in,group_up_.f()+mid,n);
                    group_host_.ptr[2*count+i]=desc(j.d,group_gate_.f()+mid,group_out_.f()+j.offset_out,n);
                    mid+=len;max_gate=std::max(max_gate,j.a.out);max_down=std::max(max_down,j.d.out);
                }
                require(ii*sizeof(float)<=group_in_.size&&oo*sizeof(float)<=group_out_.size,"group IO scratch too small");
                c_->put(group_in_.ptr,host_in_.ptr,ii*sizeof(float));
                c_->put(group_jobs_.ptr,group_host_.ptr,2*count*sizeof(D));
                cuda_detail::gemv_grouped(static_cast<const D*>(group_jobs_.ptr),int(2*count),max_gate,c_->stream);
                cuda_detail::swiglu(group_gate_.f(),group_up_.f(),int(mid),c_->stream);
                c_->put(group_jobs_.ptr,group_host_.ptr+2*count,count*sizeof(D));
                cuda_detail::gemv_grouped(static_cast<const D*>(group_jobs_.ptr),int(count),max_down,c_->stream);
                c_->get(host_out_.ptr,group_out_.ptr,oo*sizeof(float));
                ++grouped_rounds_;ffn_groups_+=count;
            }else for(const auto& j:gpu)enqueue_ffn(j.a,j.b,j.d,j.n,j.offset_in,j.offset_out);
            if(!gpu.empty())wait_gpu();
        }catch(...){
            // Drain both sides before stack inputs/results may be destroyed.
            auto error=std::current_exception();try{c_->sync();}catch(...){}try{workers_->wait();}catch(...){}
            std::rethrow_exception(error);
        }
        const auto gpu_end=Clock::now();workers_->wait();
        for(const auto& j:gpu)result[j.index]=read(host_out_,j.offset_out,j.d.out,j.n);
        expert_wall_s_+=std::chrono::duration<double>(Clock::now()-started).count();
        if(!gpu.empty())expert_gpu_s_+=std::chrono::duration<double>(gpu_end-started).count();
        expert_cpu_s_+=double(last_cpu_ns.load())*1e-9;
        gpu_jobs_+=routed_gpu_count;cpu_jobs_+=cpu.size();++expert_layers_;
        if(shared)++shared_overlap_;
        return result;
    }
#ifdef MCP5_STRATA_MMVQ
    struct NativeTask{CudaMatvec* self;const Layer* w;const Geometry* g;int layer,n;};
    static void CUDART_CB native_cpu_callback(void* opaque) noexcept {
        auto& task=*static_cast<NativeTask*>(opaque);auto& self=*task.self;
        try{self.native_cpu_work(task);}
        catch(...){
            // Never throw through a CUDA host callback or leave a pending wait.
            try{self.workers_->wait();}catch(...){}
            std::fill_n(self.mailbox_cpu_.ptr,size_t(task.n)*task.g->topk*task.g->hidden,0.0f);
            std::lock_guard<std::mutex> lock(self.native_error_mu_);if(!self.native_error_)self.native_error_=std::current_exception();
        }
    }
    void native_cpu_work(const NativeTask& task){
        const auto& g=*task.g;const auto& w=*task.w;const int n=task.n;
        using Clock=std::chrono::steady_clock;const auto started=Clock::now();
        const auto* blobs=native_table_host_.data()+size_t(task.layer)*g.experts;
        std::vector<std::vector<int>> by_expert(g.experts);size_t hit_rows=0,miss_rows=0;
        for(int j=0;j<n*g.topk;++j){const auto r=mailbox_routes_.ptr[j];
            require(r.id>=0&&r.id<g.experts&&std::isfinite(r.weight),"invalid native mailbox route");by_expert[r.id].push_back(j);}
        std::vector<int> misses;size_t hits=0;
        for(int e=0;e<g.experts;++e)if(!by_expert[e].empty()){
            if(blobs[e]){++hits;hit_rows+=by_expert[e].size();}else{misses.push_back(e);miss_rows+=by_expert[e].size();}}
        workers_->submit(misses.size(),[&](size_t k){const int e=misses[k];const auto& slots=by_expert[e];
            Batch x;x.reserve(slots.size());for(int j:slots){const float* src=mailbox_z_.ptr+size_t(j/g.topk)*g.hidden;x.emplace_back(src,src+g.hidden);}
            auto y=worker_cpu_.ffn(w.routed,x,e);
            for(size_t i=0;i<slots.size();++i)std::copy(y[i].begin(),y[i].end(),mailbox_cpu_.ptr+size_t(slots[i])*g.hidden);
        });
        workers_->wait();
        hits_+=hits;misses_+=misses.size();gpu_jobs_+=hits;cpu_jobs_+=misses.size();++expert_layers_;
        resident_gpu_rows_+=hit_rows+(g.shared?n:0);resident_cpu_rows_+=miss_rows;++native_callbacks_;
        if(g.shared)++shared_overlap_;
        expert_cpu_s_+=std::chrono::duration<double>(Clock::now()-started).count();
    }
    void native_body(const Model& m,CudaCache& kv,int n,int bucket){
        const auto& g=m.g;const int width=g.hidden;const size_t count=size_t(n)*width;
        const auto* pos=static_cast<const int32_t*>(native_pos_.ptr);
        for(int l=0;l<g.layers;++l){
            const auto& w=m.layer[l];
            for(size_t t=0;t<native_taps_.size();++t)if(native_taps_[t]==l)
                c_->get(native_features_.ptr+t*8*width,hidden_.ptr,count*sizeof(float));
            const float* norm=norm_weights_.f()+size_t(2*l)*width;
            cuda_detail::rms_norm(hidden_.f(),norm,input_.f(),width,n,g.eps,c_->stream);
            attention_device(w,g,kv,l,0,n,pos,bucket);
            cuda_detail::residual_add(hidden_.f(),output_.f(),int(count),c_->stream);
            cuda_detail::rms_norm(hidden_.f(),norm+width,resident_z_.f(),width,n,g.eps,c_->stream);
            if(l<g.dense_layers){device_ffn(w.dense.gate,w.dense.up,w.dense.down,resident_z_.f(),output_.f(),n,false);
                cuda_detail::residual_add(hidden_.f(),output_.f(),int(count),c_->stream);continue;}
            launch(w.router,weights_.at(w.router.data),resident_z_.f(),output_.f(),n);
            auto* routes=static_cast<cuda_detail::DeviceRoute*>(resident_routes_.ptr);
            const auto* blobs=static_cast<const unsigned long long*>(native_table_.ptr)+size_t(l)*g.experts;
            const int entries=n*g.topk;
            cuda_detail::route_sigmoid(output_.f(),resident_bias_.f()+size_t(l)*g.experts,routes,g.experts,g.topk,n,g.route_norm,g.route_scale,c_->stream);
            c_->get(mailbox_z_.ptr,resident_z_.ptr,count*sizeof(float));c_->get(mailbox_routes_.ptr,routes,size_t(entries)*sizeof(*routes));
            // Fork at routing, as in Strata's hybrid path. CUDA's captured
            // host node replaces the spin flag of RustingStrata's mailbox.
            check_cuda(cudaEventRecord(mailbox_stream_.route[l],c_->stream),"record native route mailbox");
            check_cuda(cudaStreamWaitEvent(mailbox_stream_.stream,mailbox_stream_.route[l],0),"wait native route mailbox");
            auto* task=&native_tasks_[size_t(n-1)*g.layers+l];
            check_cuda(cudaLaunchHostFunc(mailbox_stream_.stream,native_cpu_callback,task),"enqueue CPU expert mailbox");
            // Fixed-size rank slots are graph-safe. Only missing rows are read
            // by the reduction; GPU rows are not copied back to the CPU.
            check_cuda(cudaMemcpyAsync(resident_cpu_.ptr,mailbox_cpu_.ptr,size_t(entries)*width*sizeof(float),cudaMemcpyHostToDevice,mailbox_stream_.stream),"CPU expert mailbox H2D");
            check_cuda(cudaEventRecord(mailbox_stream_.done[l],mailbox_stream_.stream),"record CPU mailbox completion");
            auto* ptr=static_cast<unsigned long long*>(native_ptr_.ptr);auto* starts=static_cast<int32_t*>(native_starts_.ptr);
            auto* groups=static_cast<int32_t*>(native_counts_.ptr);auto* dst=static_cast<int32_t*>(native_dst_.ptr);auto* tok=static_cast<int32_t*>(native_tok_.ptr);
            cuda_detail::group_native_routes(routes,blobs,g.experts,g.topk,n,ptr,starts,groups,dst,tok,c_->stream);
            kernels::native_quantize_q8_1(resident_z_.f(),q8_.ptr,width,n,c_->stream);
            kernels::native_expert_grouped(groups_.at(w.routed.gate.data).layout,ptr,starts,groups,dst,tok,std::min(entries,g.experts),entries,q8_.ptr,native_scratch_.ptr,resident_parts_.f(),c_->stream);
            if(g.shared)device_ffn(w.shared.gate,w.shared.up,w.shared.down,resident_z_.f(),resident_parts_.f()+size_t(entries)*width,n,false);
            check_cuda(cudaStreamWaitEvent(c_->stream,mailbox_stream_.done[l],0),"join CPU expert mailbox");
            cuda_detail::reduce_native_rows(hidden_.f(),resident_parts_.f(),resident_cpu_.f(),routes,blobs,g.experts,width,n,g.topk,g.shared!=0,c_->stream);
        }
        c_->get(host_out_.ptr,hidden_.ptr,count*sizeof(float));
    }
#endif
    void device_ffn(const Tensor& a,const Tensor& b,const Tensor& d,const float* x,float* y,int n,bool count_stats=true){
        require(a.in==b.in&&a.out==b.out&&a.out==d.in,"invalid resident FFN shape");
        bool prepared=false;
        launch(a,weights_.at(a.data),x,gate_.f(),n,&prepared);
        launch(b,weights_.at(b.data),x,up_.f(),n,&prepared);
#ifdef MCP5_STRATA_MMVQ
        if(mmvq_&&kernels::native_mmvq_supported(int(d.type))){
            kernels::native_swiglu_quantize_q8_1(gate_.f(),up_.f(),q8_.ptr,d.in,n,c_->stream);
            dispatch_native(d,weights_.at(d.data),y,n);
        }else
#endif
        {cuda_detail::swiglu(gate_.f(),up_.f(),n*a.out,c_->stream);launch(d,weights_.at(d.data),gate_.f(),y,n);}
        if(count_stats)++ffn_groups_;
    }
    void resident_experts(const Layer& w,const Geometry& g,int n){
        struct Job { int expert; size_t offset; std::vector<int32_t> slots; Tensor a,b,d; };
        std::vector<std::vector<int32_t>> by_expert(g.experts);
        for(int i=0;i<n*g.topk;++i){const auto r=mailbox_routes_.ptr[i];
            require(r.id>=0&&r.id<g.experts&&std::isfinite(r.weight),"invalid resident route");by_expert[r.id].push_back(i);}
        std::vector<Job> gpu,cpu;size_t ng=0,nc=0;
        for(int e=0;e<g.experts;++e)if(!by_expert[e].empty()){
            if(frequency_&&!frozen_)groups_.at(w.routed.gate.data).frequency[e]+=by_expert[e].size();
            prepare_expert(w.routed,e);
            auto a=w.routed.gate.matrix(e),b=w.routed.up.matrix(e),d=w.routed.down.matrix(e);
            const bool hit=resident(a)&&resident(b)&&resident(d);
            auto& offset=hit?ng:nc;auto& indices=hit?mailbox_gpu_slots_:mailbox_cpu_slots_;
            const auto& slots=by_expert[e];require(offset+slots.size()<=indices.count,"resident mailbox overflow");
            std::copy(slots.begin(),slots.end(),indices.ptr+offset);
            (hit?gpu:cpu).push_back({e,offset,std::move(by_expert[e]),std::move(a),std::move(b),std::move(d)});
            offset+=(hit?gpu:cpu).back().slots.size();
        }
        const size_t routed_gpu=gpu.size();
        if(g.shared){
            std::vector<int32_t> slots(n);for(int i=0;i<n;++i)slots[i]=n*g.topk+i;
            require(ng+slots.size()<=mailbox_gpu_slots_.count,"shared mailbox overflow");
            std::copy(slots.begin(),slots.end(),mailbox_gpu_slots_.ptr+ng);
            gpu.push_back({-1,ng,std::move(slots),w.shared.gate,w.shared.up,w.shared.down});ng+=n;
        }
        using Clock=std::chrono::steady_clock;const auto started=Clock::now();
        std::atomic<int64_t> last_cpu_ns{0};
        workers_->submit(cpu.size(),[&](size_t k){
            const auto& j=cpu[k];Batch x;x.reserve(j.slots.size());
            for(int32_t slot:j.slots){const float* p=mailbox_z_.ptr+size_t(slot/g.topk)*g.hidden;x.emplace_back(p,p+g.hidden);}
            auto y=worker_cpu_.ffn(w.routed,x,j.expert);
            for(size_t i=0;i<y.size();++i)std::copy(y[i].begin(),y[i].end(),mailbox_cpu_.ptr+(j.offset+i)*g.hidden);
            const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-started).count();
            auto old=last_cpu_ns.load(std::memory_order_relaxed);while(old<ns&&!last_cpu_ns.compare_exchange_weak(old,ns,std::memory_order_relaxed)){}
        });
        try{
            if(ng){
                c_->put(resident_gpu_slots_.ptr,mailbox_gpu_slots_.ptr,ng*sizeof(int32_t));
                auto* slots=static_cast<const int32_t*>(resident_gpu_slots_.ptr);
                cuda_detail::gather_expert_rows(resident_z_.f(),slots,group_in_.f(),int(ng),g.hidden,n,g.topk,c_->stream);
                if(grouped_){
                    using D=cuda_detail::GroupedGemv;const size_t count=gpu.size();
                    require(3*count<=group_host_.count,"resident group descriptor overflow");
                    size_t mid=0;int max_gate=0,max_down=0;
                    auto desc=[&](const Tensor& t,const float* x,float* y,int b){return D{weights_.at(t.data).ptr,x,y,t.row_bytes,t.type,t.in,t.out,b};};
                    for(size_t i=0;i<count;++i){const auto& j=gpu[i];const int b=int(j.slots.size());
                        const size_t len=size_t(b)*j.a.out;require((mid+len)*sizeof(float)<=group_gate_.size,"resident group scratch overflow");
                        const float* x=group_in_.f()+j.offset*g.hidden;
                        group_host_.ptr[2*i]=desc(j.a,x,group_gate_.f()+mid,b);
                        group_host_.ptr[2*i+1]=desc(j.b,x,group_up_.f()+mid,b);
                        group_host_.ptr[2*count+i]=desc(j.d,group_gate_.f()+mid,group_out_.f()+j.offset*g.hidden,b);
                        mid+=len;max_gate=std::max(max_gate,j.a.out);max_down=std::max(max_down,j.d.out);
                    }
                    c_->put(group_jobs_.ptr,group_host_.ptr,2*count*sizeof(D));
                    cuda_detail::gemv_grouped(static_cast<const D*>(group_jobs_.ptr),int(2*count),max_gate,c_->stream);
                    cuda_detail::swiglu(group_gate_.f(),group_up_.f(),int(mid),c_->stream);
                    c_->put(group_jobs_.ptr,group_host_.ptr+2*count,count*sizeof(D));
                    cuda_detail::gemv_grouped(static_cast<const D*>(group_jobs_.ptr),int(count),max_down,c_->stream);
                    ++grouped_rounds_;ffn_groups_+=count;
                }else for(const auto& j:gpu)device_ffn(j.a,j.b,j.d,group_in_.f()+j.offset*g.hidden,group_out_.f()+j.offset*g.hidden,int(j.slots.size()));
                cuda_detail::scatter_expert_rows(group_out_.f(),slots,resident_parts_.f(),int(ng),g.hidden,c_->stream);
            }
            // No stream wait here: CPU jobs complete while GPU jobs are queued.
            workers_->wait();
            if(nc){
                c_->put(resident_cpu_slots_.ptr,mailbox_cpu_slots_.ptr,nc*sizeof(int32_t));
                c_->put(resident_cpu_.ptr,mailbox_cpu_.ptr,nc*g.hidden*sizeof(float));
                cuda_detail::scatter_expert_rows(resident_cpu_.f(),static_cast<const int32_t*>(resident_cpu_slots_.ptr),resident_parts_.f(),int(nc),g.hidden,c_->stream);
            }
            cuda_detail::reduce_expert_rows(hidden_.f(),resident_parts_.f(),static_cast<const cuda_detail::DeviceRoute*>(resident_routes_.ptr),g.hidden,n,g.topk,g.shared!=0,c_->stream);
        }catch(...){auto error=std::current_exception();try{c_->sync();}catch(...){}try{workers_->wait();}catch(...){}std::rethrow_exception(error);}
        // GPU work is asynchronous. Do not compare this host-only elapsed time
        // to stage4's fully synchronized expert wall timer.
        resident_expert_host_s_+=std::chrono::duration<double>(Clock::now()-started).count();
        expert_cpu_s_+=double(last_cpu_ns.load())*1e-9;
        gpu_jobs_+=routed_gpu;cpu_jobs_+=cpu.size();++expert_layers_;if(g.shared)++shared_overlap_;
        resident_gpu_rows_+=ng;resident_cpu_rows_+=nc;
    }
public:
    void prepare_expert(const Ffn& f,int id)override {
        auto g=groups_.find(f.gate.data);require(g!=groups_.end(),"unknown expert layer");
        const auto a=f.gate.matrix(id),b=f.up.matrix(id),d=f.down.matrix(id);
        if(weights_.count(a.data)){++hits_;return;}
        ++misses_;
        if((frequency_&&!filling_)||frozen_||g->second.used>=g->second.cap||g->second.bytes_per_expert>c_->available()||
           !cuda_detail::supported(a.type)||!cuda_detail::supported(b.type)||!cuda_detail::supported(d.type))return;
        // All three matrices admitted as a group. No partial experts.
#ifdef MCP5_STRATA_MMVQ
        if(native_group_){
            auto& group=g->second;const auto& layout=group.layout;
            Buffer blob;c_->allocate(blob,layout.bytes);
            c_->put(blob.b(),a.data,a.bytes());c_->put(blob.b()+layout.up_off,b.data,b.bytes());c_->put(blob.b()+layout.down_off,d.data,d.bytes());c_->sync();
            auto* address=blob.b();const size_t slot=size_t(group.layer)*native_table_stride_+id;
            try{
                native_blobs_.emplace(a.data,std::move(blob));
                weights_.emplace(a.data,Buffer(address,a.bytes()));weights_.emplace(b.data,Buffer(address+layout.up_off,b.bytes()));weights_.emplace(d.data,Buffer(address+layout.down_off,d.bytes()));
                native_table_host_[slot]=reinterpret_cast<unsigned long long>(address);
                c_->put(static_cast<unsigned long long*>(native_table_.ptr)+slot,&native_table_host_[slot],sizeof(unsigned long long));c_->sync();
            }catch(...){native_table_host_[slot]=0;weights_.erase(a.data);weights_.erase(b.data);weights_.erase(d.data);native_blobs_.erase(a.data);throw;}
            resident_bytes_+=layout.bytes;++group.used;return;
        }
#endif
        try{load(a);load(b);load(d);++g->second.used;}
        catch(...){unload(a);unload(b);unload(d);throw;}
    }
    bool cache_calibrating()const override{return frequency_&&!frozen_;}
    bool freeze_experts()override {
        if(frozen_)return false;
        bool rebuild=resident_bytes_>permanent_bytes_;
#ifdef MCP5_STRATA_MMVQ
        rebuild=rebuild||native_group_;
#endif
        if(frequency_){
            const size_t before=resident_bytes_;size_t placed=0;uint64_t total_rows=0,covered_rows=0;
            filling_=true;
            for(const Ffn* f:frequency_layers_){
                auto& group=groups_.at(f->gate.data);
                for(uint64_t count:group.frequency)total_rows+=count;
                for(int id:hot_experts(group.frequency,group.cap)){
                    prepare_expert(*f,id);
                    if(resident(f->gate.matrix(id))){++placed;covered_rows+=group.frequency[id];}
                }
            }
            filling_=false;rebuild=rebuild||resident_bytes_>before;
            std::cerr<<"stage7_cache_placed="<<placed<<" calibration_rows="<<total_rows<<" calibration_covered_rows="<<covered_rows<<'\n';
        }
#ifdef MCP5_STRATA_MMVQ
        native_forwards_=native_callbacks_=graph_captures_=graph_reuses_=graph_launches_=0;
#endif
        frozen_=true;std::cerr<<"expert_cache_frozen=1 resident_expert_mib="<<double(resident_bytes_-permanent_bytes_)/MiB<<'\n';hits_=misses_=0;gpu_jobs_=cpu_jobs_=expert_layers_=gpu_waits_=project_groups_=ffn_groups_=attn_groups_=fused_layers_=grouped_rounds_=shared_overlap_=0;expert_cpu_s_=expert_gpu_s_=expert_wall_s_=0;resident_layers_=resident_reads_=resident_mailboxes_=resident_gpu_rows_=resident_cpu_rows_=0;resident_expert_host_s_=0;return rebuild;}
    void stats()const override {std::cerr<<"expert_gpu_group_hits="<<hits_<<" expert_cpu_group_misses="<<misses_<<" expert_resident_mib="<<double(resident_bytes_-permanent_bytes_)/MiB<<'\n';
        if(perf_)std::cerr<<"perf_expert_layers="<<expert_layers_<<" perf_gpu_jobs="<<gpu_jobs_<<" perf_cpu_jobs="<<cpu_jobs_
            <<" perf_expert_wall_seconds="<<expert_wall_s_<<" perf_cpu_completion_seconds="<<expert_cpu_s_
            <<" perf_gpu_completion_seconds="<<expert_gpu_s_<<" perf_matrix_waits="<<gpu_waits_
            <<" perf_projection_groups="<<project_groups_<<" perf_fused_ffns="<<ffn_groups_<<" perf_device_attention="<<attn_groups_<<'\n';
        if(stage5_)std::cerr<<"stage5_resident_layers="<<resident_layers_<<" stage5_hidden_reads="<<resident_reads_
            <<" stage5_mailboxes="<<resident_mailboxes_<<" stage5_gpu_rows="<<resident_gpu_rows_<<" stage5_cpu_rows="<<resident_cpu_rows_
            <<" stage5_expert_host_seconds="<<resident_expert_host_s_<<" stage5_full_graph="<<graph_enabled_<<'\n';
#ifdef MCP5_STRATA_MMVQ
        if(native_group_)std::cerr<<"stage5_native_forwards="<<native_forwards_<<" stage5_native_callbacks="<<native_callbacks_
            <<" stage5_graph_captures="<<graph_captures_<<" stage5_graph_reuses="<<graph_reuses_<<" stage5_graph_launches="<<graph_launches_<<'\n';
#endif
        if(tc_min_rows_||greedy_gpu_||frequency_)std::cerr<<"stage7_tc_enqueues_total="<<tc_enqueues_
            <<" stage7_gpu_picks_total="<<gpu_picks_<<" stage7_logit_d2h_bytes_avoided_total="<<logit_saved_bytes_<<'\n';
        if(stage4_)std::cerr<<"stage4_fused_layers="<<fused_layers_<<" stage4_grouped_rounds="<<grouped_rounds_<<" stage4_shared_overlap="<<shared_overlap_<<'\n';
    }
private:
    bool resident(const Tensor& w)const{return weights_.count(w.data)!=0;}
    static void stage(const Batch& x,int width,Pinned& dest,size_t offset){
        require(!x.empty()&&x.size()<=8&&offset+x.size()*size_t(width)<=dest.elements,"CUDA input staging too small");
        for(const auto& row:x){require(row.size()==size_t(width),"CUDA input width mismatch");std::copy(row.begin(),row.end(),dest.ptr+offset);offset+=width;}
    }
    static Batch read(const Pinned& src,size_t offset,int width,int n){
        require(offset+size_t(width)*n<=src.elements,"CUDA output staging too small");
        Batch b;b.reserve(n);for(int i=0;i<n;++i){const float* p=src.ptr+offset+size_t(i)*width;b.emplace_back(p,p+width);}return b;
    }
    void wait_gpu(){c_->sync();++gpu_waits_;}
#ifdef MCP5_STRATA_MMVQ
    std::vector<int> device_picks(const float* logits,int rows,int vocab){
        require(rows>0&&rows<=8&&vocab>0,"GPU argmax geometry");
        kernels::logits_nonfinite_rows(logits,rows,vocab,static_cast<uint32_t*>(greedy_flags_.ptr),c_->stream);
        kernels::argmax_rows(logits,rows,vocab,greedy_scratch_.ptr,static_cast<int32_t*>(greedy_ids_.ptr),c_->stream);
        const size_t flag_count=size_t(rows)*kernels::kNonfiniteBlocks;
        c_->get(flags_host_.ptr,greedy_flags_.ptr,flag_count*sizeof(uint32_t));
        c_->get(greedy_host_.ptr,greedy_ids_.ptr,size_t(rows)*sizeof(int32_t));wait_gpu();
        for(size_t i=0;i<flag_count;++i)require(flags_host_.ptr[i]==0,"non-finite GPU logits");
        std::vector<int> ids;ids.reserve(rows);
        for(int i=0;i<rows;++i){int id=greedy_host_.ptr[i];require(id>=0&&id<vocab,"invalid GPU argmax");ids.push_back(id);}
        gpu_picks_+=rows;
        const uint64_t full=uint64_t(rows)*vocab*sizeof(float),small=flag_count*sizeof(uint32_t)+size_t(rows)*sizeof(int32_t);
        if(full>small)logit_saved_bytes_+=full-small;
        return ids;
    }
    void dispatch_native(const Tensor& w,const Buffer& data,float* y,int n){
        // Current Mini-Strata uses its own dense INT8 tensor-core kernels;
        // the legacy llama.cpp MMQ implementation is absent in this tree.
        if(tc_min_rows_&&n>=tc_min_rows_&&w.out>=1024&&kernels::dense_i8_tc_decode_enabled()&&
           kernels::dense_i8_tc_type_ok(int(w.type))&&kernels::dense_i8_tc_mmvq(int(w.type),data.ptr,q8_.ptr,y,w.in,w.out,n,c_->stream)){
            ++tc_enqueues_;return;
        }
        kernels::native_mmvq(int(w.type),data.ptr,q8_.ptr,y,w.in,w.out,n,c_->stream);
    }
#endif
    void launch(const Tensor& w,const Buffer& data,const float* x,float* y,int n,bool* activation_prepared=nullptr){
        require(w.experts==1&&n>0&&n<=8,"invalid CUDA launch geometry");
#ifdef MCP5_STRATA_MMVQ
        if(mmvq_&&kernels::native_mmvq_supported(int(w.type))){
            if(!activation_prepared||!*activation_prepared){kernels::native_quantize_q8_1(x,q8_.ptr,w.in,n,c_->stream);if(activation_prepared)*activation_prepared=true;}
            dispatch_native(w,data,y,n);return;
        }
#endif
        if(kquant_&&(w.type==12||w.type==13||w.type==14)){
            if(!activation_prepared||!*activation_prepared){cuda_detail::quantize_q8_32(x,q8_.ptr,w.in*n,c_->stream);if(activation_prepared)*activation_prepared=true;}
            cuda_detail::gemv_kquant(w.type,data.ptr,w.row_bytes,w.in,w.out,q8_.ptr,y,n,c_->stream);return;
        }
        if(warp_)cuda_detail::gemv_warp(w.type,data.ptr,w.row_bytes,w.in,w.out,x,y,n,c_->stream);
        else cuda_detail::gemv(w.type,data.ptr,w.row_bytes,w.in,w.out,x,y,n,c_->stream);
    }
    void enqueue_ffn(const Tensor& a,const Tensor& b,const Tensor& d,int n,size_t in,size_t out){
        require(a.in==b.in&&a.out==b.out&&a.out==d.in,"invalid GPU FFN shape");
        require(size_t(n)*a.in*sizeof(float)<=input_.size&&size_t(n)*a.out*sizeof(float)<=gate_.size&&
                size_t(n)*b.out*sizeof(float)<=up_.size&&size_t(n)*d.out*sizeof(float)<=output_.size&&
                in+size_t(n)*a.in<=host_in_.elements&&out+size_t(n)*d.out<=host_out_.elements,"FFN staging too small");
        c_->put(input_.ptr,host_in_.ptr+in,size_t(n)*a.in*sizeof(float));
        bool activation_prepared=false;
        launch(a,weights_.at(a.data),input_.f(),gate_.f(),n,&activation_prepared);
        launch(b,weights_.at(b.data),input_.f(),up_.f(),n,&activation_prepared);
        cuda_detail::swiglu(gate_.f(),up_.f(),n*a.out,c_->stream);
        launch(d,weights_.at(d.data),gate_.f(),output_.f(),n);
        c_->get(host_out_.ptr+out,output_.ptr,size_t(n)*d.out*sizeof(float));++ffn_groups_;
    }
    void load(const Tensor& t){
        if(weights_.count(t.data))return;
        require(t.experts==1&&cuda_detail::supported(t.type),"unsupported permanent CUDA tensor "+t.name);
        Buffer b;c_->allocate(b,t.bytes());c_->put(b.ptr,t.data,t.bytes());c_->sync();
        weights_.emplace(t.data,std::move(b));resident_bytes_+=t.bytes();
    }
    void unload(const Tensor& t){auto i=weights_.find(t.data);if(i!=weights_.end()){resident_bytes_-=i->second.size;weights_.erase(i);}}
    std::shared_ptr<Context> c_;FastCpuMatvec cpu_,worker_cpu_;bool mmvq_=false,perf_=false,warp_=false,kquant_=false,frozen_=false,stage4_=false,grouped_=false,stage5_=false;
    Pinned host_in_,host_out_;Buffer gate_,up_,q_,k_,v_,attn_gate_,attn_y_;std::unique_ptr<ExpertWorkers> workers_;int worker_count_=0;
    uint64_t gpu_jobs_=0,cpu_jobs_=0,expert_layers_=0,gpu_waits_=0,project_groups_=0,ffn_groups_=0,attn_groups_=0;
    uint64_t fused_layers_=0,grouped_rounds_=0,shared_overlap_=0;
    Buffer hidden_,norm_weights_,group_in_,group_out_,group_gate_,group_up_,group_jobs_;PinnedJobs group_host_;
    Buffer resident_z_,resident_parts_,resident_cpu_,resident_routes_,resident_bias_,resident_gpu_slots_,resident_cpu_slots_;
    Pinned mailbox_z_,mailbox_cpu_;
    PinnedArray<cuda_detail::DeviceRoute> mailbox_routes_;
    PinnedArray<int32_t> mailbox_gpu_slots_,mailbox_cpu_slots_;
    uint64_t resident_layers_=0,resident_reads_=0,resident_mailboxes_=0,resident_gpu_rows_=0,resident_cpu_rows_=0;
    double resident_expert_host_s_=0;
    double expert_cpu_s_=0,expert_gpu_s_=0,expert_wall_s_=0;
    Buffer input_,output_,q8_;std::unordered_map<const uint8_t*,Buffer> weights_;std::unordered_map<const uint8_t*,Group> groups_;
    bool native_group_=false,graph_enabled_=false;
    int tc_min_rows_=0;bool greedy_gpu_=false,frequency_=false,filling_=false;
    std::vector<const Ffn*> frequency_layers_;
    uint64_t tc_enqueues_=0,gpu_picks_=0,logit_saved_bytes_=0;
#ifdef MCP5_STRATA_MMVQ
    Buffer native_table_,native_ptr_,native_starts_,native_counts_,native_dst_,native_tok_,native_scratch_,native_pos_;
    Buffer greedy_scratch_,greedy_ids_,greedy_flags_,draft_logits_;
    PinnedArray<int32_t> greedy_host_;PinnedArray<uint32_t> flags_host_;
    int draft_rows_=0,draft_vocab_=0;
    std::unordered_map<const uint8_t*,Buffer> native_blobs_;
    int native_table_stride_=0;
    std::vector<unsigned long long> native_table_host_;
    PinnedArray<int32_t> position_host_;
    Pinned native_features_;std::vector<int> native_taps_;
    std::vector<NativeTask> native_tasks_;MailboxStream mailbox_stream_;
    std::mutex native_error_mu_;std::exception_ptr native_error_;
    std::array<bool,9> graph_warmed_{};
    std::map<std::pair<int,int>,std::unique_ptr<CapturedGraph>> graphs_;
    uint64_t native_forwards_=0,native_callbacks_=0,graph_captures_=0,graph_reuses_=0,graph_launches_=0;
#endif
    size_t resident_bytes_=0,permanent_bytes_=0,planned_bytes_=0;uint64_t hits_=0,misses_=0;
};
} // namespace
CudaBackend make_cuda(const Model& m,const DraftModel* d,int ctx,int threads,const CudaOptions& opt) {
    auto c=std::make_shared<Context>(opt.device,opt.headroom_mib);CudaBackend out;
    // Reserve cache/workspaces before assigning the remainder to routed experts.
    auto target=std::make_unique<CudaCache>(c,m.g,ctx,opt.kv,opt.attention_tile);
    auto draft=d?std::make_unique<CudaCache>(c,d->g,ctx,opt.kv,opt.attention_tile):nullptr;
    std::cerr<<"cuda_stage8_attn_tile="<<opt.attention_tile
             <<" target_attention_scratch_mib="<<double(target->attention_workspace_bytes())/MiB
             <<" draft_attention_scratch_mib="<<double(draft?draft->attention_workspace_bytes():0)/MiB<<'\n';
    out.target=std::move(target);out.draft=std::move(draft);
    std::cerr<<"cuda_kv_and_attention_workspace_mib="<<double(out.target->allocated_bytes()+(out.draft?out.draft->allocated_bytes():0))/MiB<<'\n';
    out.mv=std::make_unique<CudaMatvec>(c,m,d,threads,opt);return out;
}
} // namespace strata::minicpm5
