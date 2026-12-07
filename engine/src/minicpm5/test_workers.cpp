#include "mcp5_worker.hpp"
#include "mcp5_cache_policy.hpp"
#include <iostream>
#include <numeric>
#include <atomic>
#include <chrono>
using strata::minicpm5::ExpertWorkers;
int main(){
    try{
        using strata::minicpm5::hot_experts;
        if(hot_experts({0,5,1,5,9,0},3)!=std::vector<int>{4,1,3} ||
           hot_experts({0,0,1},10)!=std::vector<int>{2} || !hot_experts({1,2},0).empty())
            throw std::runtime_error("frequency cache ranking");
        ExpertWorkers pool(4);
        for(int repeat=0;repeat<200;++repeat){
            std::vector<int> out(127,-1);pool.submit(out.size(),[&](size_t i){out[i]=int(i)+repeat;});pool.wait();
            for(size_t i=0;i<out.size();++i)if(out[i]!=int(i)+repeat)throw std::runtime_error("missed or duplicated job");
            pool.submit(0,[](size_t){throw std::runtime_error("zero job ran");});pool.wait();
        }
        bool failed=false;pool.submit(41,[](size_t i){if(i==15)throw std::runtime_error("worker error");});
        try{pool.wait();}catch(const std::runtime_error&){failed=true;}
        if(!failed)throw std::runtime_error("worker exception lost");
        std::atomic<int> count{0};pool.submit(17,[&](size_t){++count;});pool.wait();if(count!=17)throw std::runtime_error("worker reuse after error");
        std::cout<<"MiniCPM5 persistent expert workers passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
