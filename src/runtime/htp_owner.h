#pragma once
#include "runtime/backend.h"
#include "runtime/kv_manager.h"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <memory>

namespace heteroloop {
struct OwnerStats { uint64_t submitted=0, sync_fail=0, timeout=0, generation=1; bool circuit_open=false; };
class HtpOwner {
public:
    HtpOwner(std::unique_ptr<ExecutionBackend>, KvManager &, size_t capacity = 32);
    ~HtpOwner();
    HtpOwner(const HtpOwner &) = delete;
    HtpOwner & operator=(const HtpOwner &) = delete;
    // Optional coordinator revocation is checked until the graph starts.
    std::future<StagedResult> Submit(GraphRequest,std::shared_ptr<const std::atomic_bool> revoked={});
    // One synchronous device graph. Two independent tickets still require
    // separate commits, recovery first. No prediction is published here.
    std::pair<StagedResult,StagedResult> RunPairedR2(GraphRequest current,GraphRequest previous);
    // One reserved completion slot and one reset/cancel slot cannot be consumed by graph work.
    std::future<CommitStatus> Commit(StagedResult);
    bool Cancel(const GraphRequest & r) { return store_.Cancel(r); }
    size_t CancelJob(uint64_t id) { return store_.CancelJob(id); }
    std::future<bool> Control(std::function<void(KvManager &)>);
    std::future<bool> Reset();
    OwnerStats Stats() const;
    uint64_t generation() const { return generation_.load(std::memory_order_acquire); }
    ReferenceDomain reference_domain() const {return store_.reference_domain();}
    std::thread::id thread_id() const { return thread_.get_id(); }
private:
    std::future<StagedResult> Enqueue(GraphRequest,std::shared_ptr<const std::atomic_bool>,std::shared_ptr<StagedResult>);
    void Run();
    struct Task { std::function<void()> run; };
    std::unique_ptr<ExecutionBackend> backend_;
    KvManager & store_;
    size_t capacity_;
    mutable std::mutex mutex_;
    std::condition_variable cv_, space_, started_;
    std::deque<Task> commands_, completions_, controls_;
    bool stopping_=false, ready_=false, open_=false;
    uint64_t submitted_=0, sync_fail_=0, timeout_=0;
    std::atomic<uint64_t> generation_{1};
    std::exception_ptr startup_error_;
    std::thread thread_;
};
} // namespace heteroloop
