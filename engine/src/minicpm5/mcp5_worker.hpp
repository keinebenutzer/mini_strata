#pragma once
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include <atomic>
#include <stdexcept>

namespace strata::minicpm5 {
// Single producer; submit()/wait() are called by the inference thread only.
// Workers never touch CUDA, the cache map, or a shared output row.
class ExpertWorkers {
public:
    explicit ExpertWorkers(int count) {
        try {
            for (int i=0; i<count; ++i) workers_.emplace_back([this]{loop();});
        } catch (...) {stop();throw;}
    }
    ~ExpertWorkers(){stop();}
    ExpertWorkers(const ExpertWorkers&)=delete;
    ExpertWorkers& operator=(const ExpertWorkers&)=delete;
    void submit(size_t count, std::function<void(size_t)> job) {
        std::lock_guard<std::mutex> lock(mu_);
        if (active_) throw std::logic_error("expert workers busy");
        if (!count) return;
        if (workers_.empty()) throw std::logic_error("no expert workers");
        job_=std::move(job); count_=count; next_=0; error_=nullptr;
        active_=workers_.size(); ++epoch_; wake_.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lock(mu_);
        done_.wait(lock,[this]{return active_==0;});
        job_=nullptr; auto error=error_; error_=nullptr;
        lock.unlock(); if(error)std::rethrow_exception(error);
    }
private:
    void stop() noexcept {
        {std::lock_guard<std::mutex> lock(mu_); stopping_=true;}
        wake_.notify_all(); for(auto& t:workers_) if(t.joinable())t.join();
    }
    void loop() {
        size_t epoch=0;
        for (;;) {
            {std::unique_lock<std::mutex> lock(mu_);
             wake_.wait(lock,[&]{return stopping_||epoch_!=epoch;});
             if(stopping_)return; epoch=epoch_;}
            for (;;) {
                size_t i=next_.fetch_add(1,std::memory_order_relaxed);
                if(i>=count_)break;
                try {job_(i);} catch (...) {
                    std::lock_guard<std::mutex> lock(mu_);if(!error_)error_=std::current_exception();
                }
            }
            {std::lock_guard<std::mutex> lock(mu_);if(--active_==0)done_.notify_one();}
        }
    }
    std::mutex mu_;std::condition_variable wake_,done_;
    std::vector<std::thread> workers_;std::function<void(size_t)> job_;
    std::atomic<size_t> next_{0};size_t count_=0,epoch_=0,active_=0;
    bool stopping_=false;std::exception_ptr error_;
};
} // namespace
