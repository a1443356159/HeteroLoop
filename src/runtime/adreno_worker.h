#pragma once
#include "runtime/htp_owner.h"
#include "runtime/checkpoint_pool.h"
#include "runtime/transport.h"
#include <set>

namespace heteroloop {
struct GpuCompletion { StagedResult staged; CommitStatus commit=CommitStatus::Cancelled; bool preempted=false,executed=false; };
class AdrenoWorker {
public:
    AdrenoWorker(std::unique_ptr<ExecutionBackend>,HtpOwner &,HiddenStatePool &,size_t capacity=8,PolicyConfig policy={});
    ~AdrenoWorker();
    // Transfers lease ownership even on queue rejection; reuse follows the device fence.
    std::future<GpuCompletion> Submit(GraphRequest,HiddenLease);
    std::future<GpuCompletion> Submit(GraphRequest,std::vector<HiddenLease>);
    // The coordinator retains ownership. A concurrent Release fences the slot.
    std::future<GpuCompletion> SubmitBorrowed(GraphRequest,std::vector<HiddenLease>,std::shared_ptr<const std::atomic_bool> revoked={});
    void SetQoS(QoS,bool idle=false,bool probe_known=false);
    void Cancel(uint64_t job_id);
    uint64_t staged_seq() const {return staged_seq_.load(std::memory_order_acquire);}
    bool circuit_open() const {return failures_.load(std::memory_order_acquire)>=2;}
    bool produces_reference() const {return backend_->produces_reference();}
private:
    struct Work {
        GraphRequest request;
        std::vector<HiddenLease> leases;
        std::shared_ptr<std::promise<GpuCompletion>> completion;
        bool borrowed=false;
        std::shared_ptr<const std::atomic_bool> revoked;
    };
    std::future<GpuCompletion> SubmitBatch(GraphRequest,std::vector<HiddenLease>,bool borrowed,std::shared_ptr<const std::atomic_bool> revoked={});
    void FinishLeases(const Work &);
    void Run();
    std::unique_ptr<ExecutionBackend> backend_;
    HtpOwner & owner_;HiddenStatePool & pool_;size_t capacity_;
    PolicyConfig policy_;
    std::mutex mutex_;std::condition_variable cv_;
    std::deque<Work> queue_;std::set<uint64_t> cancelled_;
    std::optional<uint64_t> active_;
    QoS qos_=QoS::GREEN;bool idle_=false,probe_known_=false,stopping_=false,release_pending_=false;
    std::atomic<uint64_t> staged_seq_{0};
    std::atomic<unsigned> failures_{0};
    std::promise<void> startup_;
    std::thread thread_;
};
} // namespace heteroloop
