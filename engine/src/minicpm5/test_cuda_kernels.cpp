// Real-device parity tests; only registered with STRATA_MCP5_GPU_TESTS=ON.
#include "mcp5_cuda_api.hpp"
#include "mcp5_ref.hpp"
#include <iostream>
#include <random>
#include <cstring>
namespace mcp = strata::minicpm5;
namespace cd = strata::minicpm5::cuda_detail;
namespace {
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct Dev {
    void* p=nullptr;explicit Dev(size_t n){ck(cudaMalloc(&p,n));}
    ~Dev(){if(p)cudaFree(p);}Dev(const Dev&)=delete;Dev& operator=(const Dev&)=delete;
    float* f() const{return static_cast<float*>(p);}
};
void compare(const mcp::Vec& a,const mcp::Vec& b,float tol,const char* tag){
    mcp::require(a.size()==b.size(),"comparison size mismatch");
    for(size_t i=0;i<a.size();++i)if(!std::isfinite(a[i])||std::abs(a[i]-b[i])>tol*(1+std::abs(b[i])))
        throw std::runtime_error(std::string(tag)+" mismatch at "+std::to_string(i)+" "+std::to_string(a[i])+" vs "+std::to_string(b[i]));
}
void gemv_test(cudaStream_t s){
    std::mt19937 rng(42);std::uniform_real_distribution<float> r(-1,1);
    constexpr int in=512,out=17,maxb=8;
    for(uint32_t type:{0u,1u,2u,8u,12u,13u,14u,30u}) {
        int be,bb;mcp::require(strata::block_geometry(type,be,bb),"unknown test type");
        size_t stride=size_t(in/be)*bb;std::vector<uint8_t> w(size_t(out)*stride);
        for(size_t i=0;i<w.size();i+=bb){
            auto* p=w.data()+i;for(int j=0;j<bb;++j)p[j]=uint8_t(rng());
            // Fixed small finite fp16/bf16 scales, varied signed quant codes.
            if(type==0){float a=r(rng);std::memcpy(p,&a,4);}
            else if(type==1){p[0]=0;p[1]=0x38;}
            else if(type==30){p[0]=0;p[1]=0x3f;}
            else if(type==14){for(int j=192;j<208;++j)p[j]=uint8_t(int(rng()%17)-8);p[208]=0;p[209]=0x20;}
            else {p[0]=0;p[1]=0x20;if(type==12||type==13){p[2]=0;p[3]=0x1c;}}
        }
        mcp::Tensor t;t.data=w.data();t.type=type;t.in=in;t.out=out;t.be=be;t.bb=bb;t.row_bytes=stride;t.name="gpu-test";
        mcp::Matvec cpu(2);mcp::Vec inputs(size_t(maxb)*in),expected(size_t(maxb)*out),actual(expected.size());
        for(auto& x:inputs)x=r(rng);
        for(int i=0;i<maxb;++i){auto y=cpu.mul(t,mcp::Vec(inputs.begin()+size_t(i)*in,inputs.begin()+size_t(i+1)*in));std::copy(y.begin(),y.end(),expected.begin()+size_t(i)*out);}
        Dev dw(w.size()),dx(inputs.size()*4),dy(actual.size()*4);ck(cudaMemcpy(dw.p,w.data(),w.size(),cudaMemcpyHostToDevice));ck(cudaMemcpy(dx.p,inputs.data(),inputs.size()*4,cudaMemcpyHostToDevice));
        for(bool warp:{false,true})for(int n:{1,2,3,7,8}){
            auto fn=warp?cd::gemv_warp:cd::gemv;fn(type,dw.p,stride,in,out,dx.f(),dy.f(),n,s);ck(cudaGetLastError());ck(cudaStreamSynchronize(s));
            ck(cudaMemcpy(actual.data(),dy.p,size_t(n)*out*4,cudaMemcpyDeviceToHost));
            compare(mcp::Vec(actual.begin(),actual.begin()+size_t(n)*out),mcp::Vec(expected.begin(),expected.begin()+size_t(n)*out),0.002f,warp?"warp quant GEMV":"quant GEMV");}

        // A grouped launch with heterogeneous batch sizes and output widths.
        // Both jobs share a weight allocation, but have disjoint activation
        // and result offsets. Compare with the independent scalar oracle.
        {
            constexpr int n1=3,n2=5,out2=11;
            const cd::GroupedGemv jobs[]={{dw.p,dx.f(),dy.f(),stride,type,in,out,n1},
                {dw.p,dx.f()+n1*in,dy.f()+n1*out,stride,type,in,out2,n2}};
            Dev dj(sizeof(jobs));ck(cudaMemcpy(dj.p,jobs,sizeof(jobs),cudaMemcpyHostToDevice));
            cd::gemv_grouped(static_cast<const cd::GroupedGemv*>(dj.p),2,out,s);ck(cudaGetLastError());ck(cudaStreamSynchronize(s));
            ck(cudaMemcpy(actual.data(),dy.p,(n1*out+n2*out2)*4,cudaMemcpyDeviceToHost));
            mcp::Vec wanted(expected.begin(),expected.begin()+n1*out);
            for(int i=n1;i<n1+n2;++i)wanted.insert(wanted.end(),expected.begin()+i*out,expected.begin()+i*out+out2);
            compare(mcp::Vec(actual.begin(),actual.begin()+wanted.size()),wanted,0.002f,"grouped GEMV");
        }
        if(type==12||type==13||type==14){
            // Reconstruct Q8/32 activations independently on the CPU and use
            // the unchanged float dequant reference for the expected dot.
            mcp::Vec deq=inputs;
            for(size_t i=0;i<deq.size();i+=32){float m=0;for(int j=0;j<32;++j)m=std::max(m,std::abs(inputs[i+j]));float d=m/127.f;
                for(int j=0;j<32;++j)deq[i+j]=d?d*std::nearbyint(inputs[i+j]/d):0.f;}
            for(int i=0;i<maxb;++i){auto y=cpu.mul(t,mcp::Vec(deq.begin()+size_t(i)*in,deq.begin()+size_t(i+1)*in));std::copy(y.begin(),y.end(),expected.begin()+size_t(i)*out);}
            Dev aq(size_t(maxb)*in/32*36);cd::quantize_q8_32(dx.f(),aq.p,maxb*in,s);
            for(int n:{1,2,3,7,8}){cd::gemv_kquant(type,dw.p,stride,in,out,aq.p,dy.f(),n,s);ck(cudaGetLastError());ck(cudaStreamSynchronize(s));
                ck(cudaMemcpy(actual.data(),dy.p,size_t(n)*out*4,cudaMemcpyDeviceToHost));
                compare(mcp::Vec(actual.begin(),actual.begin()+size_t(n)*out),mcp::Vec(expected.begin(),expected.begin()+size_t(n)*out),0.003f,"K-quant integer GEMV");}
        }

    }
}
void fusion_test(cudaStream_t s){
    constexpr int n=259;
    mcp::Vec a(n),b(n),expected(n),actual(n);std::mt19937 rng(31);std::uniform_real_distribution<float> r(-3,3);
    for(int i=0;i<n;++i){a[i]=r(rng);b[i]=r(rng);expected[i]=a[i]*mcp::sigmoid(a[i])*b[i];}
    Dev da(n*4),db(n*4);ck(cudaMemcpy(da.p,a.data(),n*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(db.p,b.data(),n*4,cudaMemcpyHostToDevice));
    cd::swiglu(da.f(),db.f(),n,s);ck(cudaGetLastError());ck(cudaStreamSynchronize(s));ck(cudaMemcpy(actual.data(),da.p,n*4,cudaMemcpyDeviceToHost));compare(actual,expected,2e-6f,"SwiGLU");
    for(int i=0;i<n;++i)expected[i]=a[i]*mcp::sigmoid(b[i]);
    ck(cudaMemcpy(da.p,a.data(),n*4,cudaMemcpyHostToDevice));cd::sigmoid_gate(da.f(),db.f(),n,s);ck(cudaGetLastError());ck(cudaStreamSynchronize(s));ck(cudaMemcpy(actual.data(),da.p,n*4,cudaMemcpyDeviceToHost));compare(actual,expected,2e-6f,"attention gate");
    {
        constexpr int width=259,batch=3; mcp::Vec input(width*batch),w(width),want(width*batch),got(width*batch);
        for(auto& x:input)x=r(rng);for(auto& x:w)x=r(rng);
        Dev di(input.size()*4),dw(w.size()*4),dn(input.size()*4);
        ck(cudaMemcpy(di.p,input.data(),input.size()*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(dw.p,w.data(),w.size()*4,cudaMemcpyHostToDevice));
        cd::rms_norm(di.f(),dw.f(),dn.f(),width,batch,1e-6f,s);
        for(int i=0;i<batch;++i){auto row=mcp::rms(mcp::Vec(input.begin()+i*width,input.begin()+(i+1)*width),w,1e-6f);
            std::copy(row.begin(),row.end(),want.begin()+i*width);}
        ck(cudaGetLastError());ck(cudaStreamSynchronize(s));ck(cudaMemcpy(got.data(),dn.p,got.size()*4,cudaMemcpyDeviceToHost));compare(got,want,2e-6f,"RMSNorm");
        cd::residual_add(di.f(),dn.f(),int(input.size()),s);ck(cudaGetLastError());ck(cudaStreamSynchronize(s));
        for(size_t i=0;i<want.size();++i)want[i]+=input[i];
        ck(cudaMemcpy(got.data(),di.p,got.size()*4,cudaMemcpyDeviceToHost));compare(got,want,2e-6f,"residual add");
    }
    constexpr int heads=3,dim=128,rot=96,batch=3,start=4096;
    mcp::Vec input(heads*dim*batch);for(auto& x:input)x=r(rng);expected=input;
    for(int i=0;i<batch;++i){mcp::Vec row(input.begin()+i*heads*dim,input.begin()+(i+1)*heads*dim);mcp::rotary(row,heads,dim,rot,start+i,5000000.f,1.f);std::copy(row.begin(),row.end(),expected.begin()+i*heads*dim);}
    Dev dr(input.size()*4);ck(cudaMemcpy(dr.p,input.data(),input.size()*4,cudaMemcpyHostToDevice));cd::rope(dr.f(),heads,dim,rot,start,batch,5000000.f,1.f,s);ck(cudaGetLastError());ck(cudaStreamSynchronize(s));actual.resize(input.size());ck(cudaMemcpy(actual.data(),dr.p,input.size()*4,cudaMemcpyDeviceToHost));compare(actual,expected,0.001f,"RoPE");
}
void resident_test(cudaStream_t s){
    constexpr int E=160,K=16,B=3,W=67,R=B*K+B;
    std::mt19937 rng(77);std::uniform_real_distribution<float> d(-3,3);
    mcp::Vec logits(E*B),bias(E),input(B*W),parts(R*W),cpu(R*W),h(B*W),want(B*W),actual(B*W);
    for(auto& x:logits)x=d(rng);for(auto& x:bias)x=d(rng)*.15f;
    // Exact ties must prefer the smaller ID. Add an all-tie row.
    std::fill(logits.begin()+E,logits.begin()+2*E,0.f);std::fill(bias.begin(),bias.end(),0.f);
    for(int e=0;e<E;e+=5)bias[e]=.2f;
    for(auto& x:input)x=d(rng);for(auto& x:parts)x=d(rng);for(auto& x:cpu)x=d(rng);for(auto& x:h)x=d(rng);
    std::vector<cd::DeviceRoute> routes(B*K);std::vector<unsigned long long> blobs(E);
    for(int e=0;e<E;++e)blobs[e]=(e%2==0)?static_cast<unsigned long long>(e+1):0;
    Dev dl(logits.size()*4),db(bias.size()*4),dr(routes.size()*sizeof(cd::DeviceRoute)),dblob(blobs.size()*8);
    ck(cudaMemcpy(dl.p,logits.data(),logits.size()*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(db.p,bias.data(),bias.size()*4,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dblob.p,blobs.data(),blobs.size()*8,cudaMemcpyHostToDevice));
    cd::route_sigmoid(dl.f(),db.f(),static_cast<cd::DeviceRoute*>(dr.p),E,K,B,true,3.66f,s);
    ck(cudaGetLastError());ck(cudaStreamSynchronize(s));ck(cudaMemcpy(routes.data(),dr.p,routes.size()*sizeof(cd::DeviceRoute),cudaMemcpyDeviceToHost));
    for(int b=0;b<B;++b){auto expected=mcp::route(mcp::Vec(logits.begin()+b*E,logits.begin()+(b+1)*E),bias,K,true,3.66f);
        for(int k=0;k<K;++k){const auto r=routes[b*K+k];mcp::require(r.id==expected[k].id&&std::abs(r.weight-expected[k].weight)<1e-6f,"MiniCPM5 router mismatch");}}
    Dev dp(B*K*8),ds((B*K+1)*4),dn(4),dd(B*K*4),dt(B*K*4);
    cd::group_native_routes(static_cast<const cd::DeviceRoute*>(dr.p),static_cast<const unsigned long long*>(dblob.p),E,K,B,
        static_cast<unsigned long long*>(dp.p),static_cast<int32_t*>(ds.p),static_cast<int32_t*>(dn.p),static_cast<int32_t*>(dd.p),static_cast<int32_t*>(dt.p),s);
    ck(cudaGetLastError());ck(cudaStreamSynchronize(s));int groups=0;ck(cudaMemcpy(&groups,dn.p,4,cudaMemcpyDeviceToHost));
    std::vector<unsigned long long> ptr(groups);std::vector<int32_t> starts(groups+1),dst(B*K),tok(B*K);
    ck(cudaMemcpy(ptr.data(),dp.p,ptr.size()*8,cudaMemcpyDeviceToHost));ck(cudaMemcpy(starts.data(),ds.p,starts.size()*4,cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(dst.data(),dd.p,dst.size()*4,cudaMemcpyDeviceToHost));ck(cudaMemcpy(tok.data(),dt.p,tok.size()*4,cudaMemcpyDeviceToHost));
    std::vector<int> seen(B*K);
    for(int g=0;g<groups;++g)for(int j=starts[g];j<starts[g+1];++j){mcp::require(dst[j]>=0&&dst[j]<B*K&&tok[j]==dst[j]/K&&ptr[g]==blobs[routes[dst[j]].id],"native group table mismatch");++seen[dst[j]];}
    for(int j=0;j<B*K;++j)mcp::require(seen[j]==int(blobs[routes[j].id]!=0),"native group missing/duplicate row");
    Dev dg(parts.size()*4),dc(cpu.size()*4),dh(h.size()*4);
    ck(cudaMemcpy(dg.p,parts.data(),parts.size()*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(dc.p,cpu.data(),cpu.size()*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(dh.p,h.data(),h.size()*4,cudaMemcpyHostToDevice));
    want=h;
    for(int b=0;b<B;++b){mcp::Vec sum(W,0);for(int k=0;k<K;++k){int j=b*K+k;const auto& a=blobs[routes[j].id]?parts:cpu;
            mcp::add(sum,mcp::Vec(a.begin()+j*W,a.begin()+(j+1)*W),routes[j].weight);}
        mcp::add(sum,mcp::Vec(parts.begin()+(B*K+b)*W,parts.begin()+(B*K+b+1)*W));for(int j=0;j<W;++j)want[b*W+j]+=sum[j];}
    cd::reduce_native_rows(dh.f(),dg.f(),dc.f(),static_cast<const cd::DeviceRoute*>(dr.p),static_cast<const unsigned long long*>(dblob.p),E,W,B,K,true,s);
    ck(cudaGetLastError());ck(cudaStreamSynchronize(s));ck(cudaMemcpy(actual.data(),dh.p,actual.size()*4,cudaMemcpyDeviceToHost));compare(actual,want,2e-6f,"native mixed reduction");
    // Scatter and gather in deliberately shuffled rank order, including shared rows.
    std::vector<int32_t> slots={0,K+2,2*K+1,B*K+2};Dev dslots(slots.size()*4),din(input.size()*4),dgather(slots.size()*W*4),dscatter(parts.size()*4);
    ck(cudaMemcpy(dslots.p,slots.data(),slots.size()*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(din.p,input.data(),input.size()*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(dscatter.p,parts.data(),parts.size()*4,cudaMemcpyHostToDevice));
    cd::gather_expert_rows(din.f(),static_cast<const int32_t*>(dslots.p),dgather.f(),int(slots.size()),W,B,K,s);
    cd::scatter_expert_rows(dgather.f(),static_cast<const int32_t*>(dslots.p),dscatter.f(),int(slots.size()),W,s);
    ck(cudaGetLastError());ck(cudaStreamSynchronize(s));mcp::Vec got(parts.size());ck(cudaMemcpy(got.data(),dscatter.p,got.size()*4,cudaMemcpyDeviceToHost));
    for(int slot:slots){int row=slot<B*K?slot/K:slot-B*K;std::copy(input.begin()+row*W,input.begin()+(row+1)*W,parts.begin()+slot*W);}compare(got,parts,0.f,"resident gather/scatter");
}
void kv_test(cudaStream_t s){
    mcp::Geometry g;g.heads=8;g.kv_heads=2;g.head_dim=32;
    constexpr int len=11,start=8,batch=3;
    std::mt19937 rng(9);std::uniform_real_distribution<float> r(-.7f,.7f);
    mcp::Vec k(size_t(len)*g.kvdim()),v(k.size()),q(size_t(batch)*g.qdim());
    for(auto& x:k)x=r(rng);for(auto& x:v)x=r(rng);for(auto& x:q)x=r(rng);
    constexpr int cap=16;
    Dev dx(k.size()*4),dq(q.size()*4),dy(q.size()*4),ds(size_t(batch)*g.heads*cap*4),dpos(4);
    ck(cudaMemcpy(dq.p,q.data(),q.size()*4,cudaMemcpyHostToDevice));
    for(int fmt=0;fmt<3;++fmt){size_t bytes=fmt==0?k.size()*4:fmt==1?k.size()*2:k.size()/32*18;size_t row=bytes/len;Dev dk(row*cap),dv(row*cap);
        ck(cudaMemcpy(dx.p,k.data(),k.size()*4,cudaMemcpyHostToDevice));cd::kv_store(fmt,dx.f(),dk.p,int(k.size()),s);ck(cudaGetLastError());ck(cudaStreamSynchronize(s));
        ck(cudaMemcpy(dx.p,v.data(),v.size()*4,cudaMemcpyHostToDevice));cd::kv_store(fmt,dx.f(),dv.p,int(v.size()),s);ck(cudaGetLastError());ck(cudaStreamSynchronize(s));
        auto read=[&](void* p){std::vector<uint8_t>b(bytes);ck(cudaMemcpy(b.data(),p,bytes,cudaMemcpyDeviceToHost));mcp::Vec a(k.size());
            if(fmt==0)std::memcpy(a.data(),b.data(),bytes);else if(fmt==1)strata::dequantize_f16(b.data(),a.data(),int(a.size()));
            else for(size_t i=0;i<a.size()/32;++i)strata::dequantize_q4_0(b.data()+i*18,a.data()+i*32);return a;};
        mcp::Kv oracle{read(dk.p),read(dv.p)};
        for(bool noncausal:{false,true}){cd::attend(fmt,dk.p,dv.p,g.kvdim(),g.head_dim,g.heads,g.kv_heads,start,batch,noncausal,dq.f(),ds.f(),dy.f(),s);ck(cudaGetLastError());ck(cudaStreamSynchronize(s));
            mcp::Vec y(q.size());ck(cudaMemcpy(y.data(),dy.p,y.size()*4,cudaMemcpyDeviceToHost));
            for(int i=0;i<batch;++i){mcp::Vec qr(q.begin()+size_t(i)*g.qdim(),q.begin()+size_t(i+1)*g.qdim());auto expected=mcp::attention(g,qr,oracle,noncausal?len-1:start+i);
                compare(mcp::Vec(y.begin()+size_t(i)*g.qdim(),y.begin()+size_t(i+1)*g.qdim()),expected,0.0002f,"GQA KV");}}
        for(int pos:{start,3}){
            // Write a tentative suffix at a device position, then overwrite it
            // at a shorter logical position. Unwritten padded cells must not be read.
            ck(cudaMemcpy(dpos.p,&pos,4,cudaMemcpyHostToDevice));
            ck(cudaMemcpy(dx.p,k.data()+size_t(pos)*g.kvdim(),size_t(batch)*g.kvdim()*4,cudaMemcpyHostToDevice));
            cd::kv_store_at(fmt,dx.f(),dk.p,g.kvdim(),batch,static_cast<const int32_t*>(dpos.p),s);
            ck(cudaGetLastError());ck(cudaStreamSynchronize(s));
            ck(cudaMemcpy(dx.p,v.data()+size_t(pos)*g.kvdim(),size_t(batch)*g.kvdim()*4,cudaMemcpyHostToDevice));
            cd::kv_store_at(fmt,dx.f(),dv.p,g.kvdim(),batch,static_cast<const int32_t*>(dpos.p),s);
            cd::attend_at(fmt,dk.p,dv.p,g.kvdim(),g.head_dim,g.heads,g.kv_heads,static_cast<const int32_t*>(dpos.p),batch,cap,dq.f(),ds.f(),dy.f(),s);
            ck(cudaGetLastError());ck(cudaStreamSynchronize(s));mcp::Vec y(q.size());ck(cudaMemcpy(y.data(),dy.p,y.size()*4,cudaMemcpyDeviceToHost));
            for(int i=0;i<batch;++i){mcp::Vec qr(q.begin()+size_t(i)*g.qdim(),q.begin()+size_t(i+1)*g.qdim());auto expected=mcp::attention(g,qr,oracle,pos+i);
                compare(mcp::Vec(y.begin()+size_t(i)*g.qdim(),y.begin()+size_t(i+1)*g.qdim()),expected,.0002f,"device-position padded KV");}
        }
    }
}
// Cross-tile parity, padding with poisoned storage, and real graph replay
// after changing the position both forwards and backwards across tile edges.
void split_kv_test(cudaStream_t s){
    mcp::Geometry g;g.heads=8;g.kv_heads=2;g.head_dim=128;
    constexpr int cap=1024,batch=3;
    std::mt19937 rng(1701);std::uniform_real_distribution<float> r(-1.3f,1.3f);
    mcp::Vec k(size_t(cap)*g.kvdim()),v(k.size()),q(size_t(batch)*g.qdim());
    for(auto& x:k)x=r(rng);for(auto& x:v)x=r(rng);for(auto& x:q)x=r(rng);
    Dev dx(k.size()*4),dq(q.size()*4),dy(q.size()*4),dpos(4);
    ck(cudaMemcpy(dq.p,q.data(),q.size()*4,cudaMemcpyHostToDevice));
    for(int fmt=0;fmt<3;++fmt){
        size_t bytes=fmt==0?k.size()*4:fmt==1?k.size()*2:k.size()/32*18;
        Dev dk(bytes),dv(bytes);const int len=700;const size_t used=bytes/cap*len;
        ck(cudaMemset(dk.p,255,bytes));ck(cudaMemset(dv.p,255,bytes));
        ck(cudaMemcpy(dx.p,k.data(),k.size()*4,cudaMemcpyHostToDevice));cd::kv_store(fmt,dx.f(),dk.p,len*g.kvdim(),s);ck(cudaStreamSynchronize(s));
        ck(cudaMemcpy(dx.p,v.data(),v.size()*4,cudaMemcpyHostToDevice));cd::kv_store(fmt,dx.f(),dv.p,len*g.kvdim(),s);ck(cudaStreamSynchronize(s));
        auto read=[&](void* p){std::vector<uint8_t> b(used);ck(cudaMemcpy(b.data(),p,used,cudaMemcpyDeviceToHost));mcp::Vec a(size_t(len)*g.kvdim());
            if(fmt==0)std::memcpy(a.data(),b.data(),used);else if(fmt==1)strata::dequantize_f16(b.data(),a.data(),int(a.size()));
            else {for(size_t i=0;i<a.size()/32;++i)strata::dequantize_q4_0(b.data()+i*18,a.data()+i*32);}return a;};
        mcp::Kv oracle{read(dk.p),read(dv.p)};
        auto verify=[&](int pos,bool noncausal){
            ck(cudaGetLastError());ck(cudaStreamSynchronize(s));mcp::Vec y(q.size());ck(cudaMemcpy(y.data(),dy.p,y.size()*4,cudaMemcpyDeviceToHost));
            for(int i=0;i<batch;++i){mcp::Vec qr(q.begin()+size_t(i)*g.qdim(),q.begin()+size_t(i+1)*g.qdim());
                auto expected=mcp::attention(g,qr,oracle,noncausal?pos+batch-1:pos+i);
                compare(mcp::Vec(y.begin()+size_t(i)*g.qdim(),y.begin()+size_t(i+1)*g.qdim()),expected,0.0003f,"split-K GQA");}
        };
        for(int tile:{128,256,512}){
            const size_t scratch=cd::split_attention_floats(cap,batch,g.heads,g.head_dim,tile)*4;
            Dev dp(scratch);ck(cudaMemset(dp.p,255,scratch));
            for(int pos:{0,tile-2,tile,tile+1,697})for(bool noncausal:{false,true}){
                cd::attend_split(fmt,dk.p,dv.p,g.kvdim(),g.head_dim,g.heads,g.kv_heads,pos,batch,noncausal,nullptr,pos+batch,tile,dq.f(),dp.f(),dy.f(),s);
                verify(pos,noncausal);
            }
            cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
            ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            cd::attend_split(fmt,dk.p,dv.p,g.kvdim(),g.head_dim,g.heads,g.kv_heads,0,batch,false,
                static_cast<const int32_t*>(dpos.p),cap,tile,dq.f(),dp.f(),dy.f(),s);
            ck(cudaStreamEndCapture(s,&graph));ck(cudaGraphInstantiate(&exec,graph,0));ck(cudaGraphDestroy(graph));
            for(int pos:{697,tile-2,tile+1,0,697}){
                ck(cudaMemcpyAsync(dpos.p,&pos,4,cudaMemcpyHostToDevice,s));ck(cudaGraphLaunch(exec,s));verify(pos,false);
            }
            ck(cudaGraphExecDestroy(exec));
        }
    }
}

// Optional, isolated timing of one target attention layer. Not part of CTest.
// Compare the same Q4_0 K/V, positions, query rows and graph launch overhead.
void attention_bench(cudaStream_t s){
    constexpr int heads=32,kvheads=2,d=128,width=kvheads*d,batch=3,cap=65536;
    constexpr int repeats=5;
    std::mt19937 rng(842);std::uniform_real_distribution<float> r(-1.f,1.f);
    mcp::Vec kv(size_t(cap)*width),q(size_t(batch)*heads*d);
    for(auto& x:kv)x=r(rng);for(auto& x:q)x=r(rng);
    Dev dx(kv.size()*4),dk(kv.size()/32*18),dv(kv.size()/32*18),dq(q.size()*4),dy(q.size()*4),dpos(4);
    ck(cudaMemcpy(dx.p,kv.data(),kv.size()*4,cudaMemcpyHostToDevice));
    cd::kv_store(2,dx.f(),dk.p,int(kv.size()),s);cd::kv_store(2,dx.f(),dv.p,int(kv.size()),s);
    ck(cudaMemcpy(dq.p,q.data(),q.size()*4,cudaMemcpyHostToDevice));ck(cudaStreamSynchronize(s));
    std::cout<<"context,tile,batch,attention_ms_per_layer,speedup_vs_legacy\n";
    for(int len:{256,512,2048,8192,16384,32768,65536}){
        int pos=len-batch;ck(cudaMemcpy(dpos.p,&pos,4,cudaMemcpyHostToDevice));
        float legacy=0;
        for(int tile:{0,128,256,512}){
            size_t floats=tile?cd::split_attention_floats(len,batch,heads,d,tile):size_t(batch)*heads*len;
            Dev dp(floats*sizeof(float));
            auto launch=[&]{if(tile)cd::attend_split(2,dk.p,dv.p,width,d,heads,kvheads,0,batch,false,
                    static_cast<const int32_t*>(dpos.p),len,tile,dq.f(),dp.f(),dy.f(),s);
                else cd::attend_at(2,dk.p,dv.p,width,d,heads,kvheads,static_cast<const int32_t*>(dpos.p),batch,len,dq.f(),dp.f(),dy.f(),s);};
            launch();ck(cudaGetLastError());ck(cudaStreamSynchronize(s));
            cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
            ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));launch();
            ck(cudaStreamEndCapture(s,&graph));ck(cudaGraphInstantiate(&exec,graph,0));ck(cudaGraphDestroy(graph));
            ck(cudaGraphLaunch(exec,s));ck(cudaStreamSynchronize(s));
            cudaEvent_t a=nullptr,b=nullptr;ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));
            ck(cudaEventRecord(a,s));for(int i=0;i<repeats;++i)ck(cudaGraphLaunch(exec,s));ck(cudaEventRecord(b,s));ck(cudaEventSynchronize(b));
            float ms=0;ck(cudaEventElapsedTime(&ms,a,b));ms/=repeats;
            ck(cudaEventDestroy(a));ck(cudaEventDestroy(b));ck(cudaGraphExecDestroy(exec));
            if(!tile)legacy=ms;
            std::cout<<len<<','<<tile<<','<<batch<<','<<ms<<','<<(ms>0?legacy/ms:0)<<std::endl;
        }
    }
}

}
int main(int argc,char** argv){cudaStream_t s=nullptr;try{ck(cudaSetDevice(0));ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
if(argc==2&&std::string(argv[1])=="--bench-attn"){attention_bench(s);ck(cudaStreamDestroy(s));s=nullptr;return 0;}
if(argc!=1)throw std::runtime_error("usage: minicpm5_cuda_kernel_test [--bench-attn]");gemv_test(s);fusion_test(s);resident_test(s);kv_test(s);split_kv_test(s);ck(cudaStreamDestroy(s));s=nullptr;std::cout<<"MiniCPM5 CUDA GEMV and KV parity passed\n";return 0;}
catch(const std::exception& e){if(s)cudaStreamDestroy(s);std::cerr<<e.what()<<'\n';return 1;}}
