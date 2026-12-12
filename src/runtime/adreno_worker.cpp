#include "runtime/adreno_worker.h"
#include <algorithm>
#include <chrono>

namespace heteroloop {
AdrenoWorker::AdrenoWorker(std::unique_ptr<ExecutionBackend> b,HtpOwner & h,HiddenStatePool & p,size_t c,PolicyConfig policy):backend_(std::move(b)),owner_(h),pool_(p),capacity_(c),policy_(std::move(policy)) {
    policy_.Validate();
    if(!backend_||!c)throw std::invalid_argument("GPU worker configuration");
    if(backend_->reference_domain()!=owner_.reference_domain())throw std::invalid_argument("repair lane reference domain mismatch");
    auto started=startup_.get_future();
    thread_=std::thread([this]{Run();});
    try{started.get();}catch(...){thread_.join();throw;}
}
AdrenoWorker::~AdrenoWorker(){ {std::lock_guard<std::mutex> lock(mutex_);stopping_=true;}cv_.notify_all();thread_.join();}
std::future<GpuCompletion> AdrenoWorker::Submit(GraphRequest r,HiddenLease lease) {
    return Submit(std::move(r),std::vector<HiddenLease>{lease});
}
std::future<GpuCompletion> AdrenoWorker::Submit(GraphRequest r,std::vector<HiddenLease> leases) {
    return SubmitBatch(std::move(r),std::move(leases),false);
}
std::future<GpuCompletion> AdrenoWorker::SubmitBorrowed(GraphRequest r,std::vector<HiddenLease> leases,std::shared_ptr<const std::atomic_bool> revoked) {
    return SubmitBatch(std::move(r),std::move(leases),true,std::move(revoked));
}
void AdrenoWorker::FinishLeases(const Work & w){
    for(auto l:w.leases){
        if(!w.borrowed)pool_.Release(l);
        pool_.CompleteFence(l);
    }
}
std::future<GpuCompletion> AdrenoWorker::SubmitBatch(GraphRequest r,std::vector<HiddenLease> leases,bool borrowed,std::shared_ptr<const std::atomic_bool> revoked) {
    if(leases.empty()&&r.recovery)throw std::invalid_argument("GPU resume requires checkpoint leases");
    auto p=std::make_shared<std::promise<GpuCompletion>>();auto f=p->get_future();
    std::lock_guard<std::mutex> lock(mutex_);
    Work work{std::move(r),std::move(leases),p,borrowed,std::move(revoked)};
    pool_.MarkInFlight(work.leases);
    if(stopping_||queue_.size()>=capacity_){
        GpuCompletion c;c.staged.status=BackendStatus::BACKPRESSURE;owner_.Cancel(work.request);
        FinishLeases(work);c.staged.request=std::move(work.request);p->set_value(std::move(c));return f;
    }
    try{queue_.push_back(std::move(work));}
    catch(...){owner_.Cancel(work.request);FinishLeases(work);throw;}
    cv_.notify_one();return f;
}
void AdrenoWorker::SetQoS(QoS q,bool idle,bool known){
    std::lock_guard<std::mutex> lock(mutex_);
    qos_=q;idle_=idle&&known;probe_known_=known;
    if(q==QoS::URGENT)release_pending_=true;
    cv_.notify_one();
}
void AdrenoWorker::Cancel(uint64_t id){
    std::lock_guard<std::mutex> lock(mutex_);
    // Revoke the manager ticket even if the result is already in the owner's queue.
    owner_.CancelJob(id);
    if(active_==id||std::any_of(queue_.begin(),queue_.end(),[id](const Work & w){return w.request.id==id;}))cancelled_.insert(id);
    cv_.notify_one();
}
void AdrenoWorker::Run() {
    try{backend_->BindOwner(std::this_thread::get_id());if(!backend_->Reset(owner_.generation()))throw std::runtime_error("GPU initialization failed");startup_.set_value();}
    catch(...){startup_.set_exception(std::current_exception());return;}
    uint64_t backend_generation=owner_.generation();
    auto last_completion=std::chrono::steady_clock::time_point::min();
    for(;;) {
        Work w;bool release=false,skip=false,stop=false;
        {
            std::unique_lock<std::mutex> lock(mutex_);cv_.wait(lock,[this]{return stopping_||!queue_.empty()||release_pending_;});
            release=release_pending_;release_pending_=false;stop=stopping_;
            if(queue_.empty()) {lock.unlock();if(release)backend_->ReleaseWorkspace();if(stop)break;continue;}
            w=std::move(queue_.front());queue_.pop_front();active_=w.request.id;
            if(qos_==QoS::YELLOW&&(policy_.resource_admission||!probe_known_)&&last_completion!=std::chrono::steady_clock::time_point::min()) {
                const auto ready=last_completion+std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double,std::milli>(policy_.yellow_batch_gap_ms));
                cv_.wait_until(lock,ready,[&]{return stopping_||qos_>=QoS::RED||cancelled_.count(w.request.id);});
            }
            // This is the dispatch boundary. No GPU graph can be enqueued after RED is observed.
            skip=stopping_||circuit_open()||cancelled_.count(w.request.id)||w.request.end-w.request.begin>policy_.max_gpu_batch||
                !PolicyGuard::AllowBatch(w.request.end-w.request.begin,qos_,idle_&&w.request.idle_evidence,w.request.allow_b8,probe_known_);
        }
        if(release)backend_->ReleaseWorkspace();
        GpuCompletion c;c.staged.request=w.request;
        if(skip){c.preempted=true;c.staged.status=BackendStatus::CANCELLED;}
        else {
            try{
                if(w.request.device_generation!=owner_.generation())c.staged.status=BackendStatus::STALE_GENERATION;
                else {
                    if(backend_generation!=w.request.device_generation){if(!backend_->Reset(w.request.device_generation))throw std::runtime_error("GPU reset failed");backend_generation=w.request.device_generation;}
                    c.staged=backend_->ExecuteAdmitted(w.request,[this,&w]{
                        std::lock_guard<std::mutex> lock(mutex_);
                        return stopping_||cancelled_.count(w.request.id)||(w.revoked&&w.revoked->load())||
                            !PolicyGuard::AllowBatch(w.request.end-w.request.begin,qos_,idle_&&w.request.idle_evidence,w.request.allow_b8,probe_known_);
                    });
                    c.executed=c.staged.status==BackendStatus::OK;
                }
            }catch(...){c.staged.status=BackendStatus::SYNC_FAIL;}
            if(c.staged.status==BackendStatus::SYNC_FAIL||c.staged.status==BackendStatus::TIMEOUT)failures_.fetch_add(1,std::memory_order_release);
            else if(c.staged.status==BackendStatus::OK)failures_.store(0,std::memory_order_release);
            bool cancelled=false;
            {std::lock_guard<std::mutex> lock(mutex_);cancelled=stopping_||cancelled_.count(w.request.id);}
            if(cancelled)c.staged.status=BackendStatus::CANCELLED;
            if(c.staged.status==BackendStatus::OK&&c.staged.staging_visible) {
                staged_seq_.fetch_add(1,std::memory_order_release);
                // Release only publishes a CPU descriptor; backend Execute must have fenced the device.
                try{c.commit=owner_.Commit(c.staged).get();}
                catch(...){c.staged.status=BackendStatus::SYNC_FAIL;}
            }
        }
        if(c.commit!=CommitStatus::Committed)owner_.Cancel(w.request);
        FinishLeases(w);
        last_completion=std::chrono::steady_clock::now();
        {std::lock_guard<std::mutex> lock(mutex_);cancelled_.erase(w.request.id);active_.reset();}
        w.request.modules.reset();
        w.completion->set_value(std::move(c));
    }
    try{backend_->Shutdown();}catch(...){/* shutdown cannot unwind the worker */}
}
} // namespace heteroloop
