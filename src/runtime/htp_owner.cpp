#include "runtime/htp_owner.h"
#include <chrono>

namespace heteroloop {
namespace { std::atomic<bool> process_owner_active{false};std::atomic<uint64_t> process_generation{0}; }
HtpOwner::HtpOwner(std::unique_ptr<ExecutionBackend> b,KvManager & s,size_t capacity) : backend_(std::move(b)),store_(s),capacity_(capacity) {
    if(!backend_ || !capacity) throw std::invalid_argument("HTP owner configuration");
    if(!(backend_->layout()==store_.layout()))throw std::invalid_argument("layout mismatch");
    if(!backend_->produces_reference()||backend_->reference_domain()!=store_.reference_domain())throw std::invalid_argument("foreground owner reference domain mismatch");
    bool expected=false;
    if(!process_owner_active.compare_exchange_strong(expected,true))throw std::logic_error("only one HTP submission owner is permitted per process");
    generation_.store(++process_generation,std::memory_order_release);
    try{thread_=std::thread([this]{Run();});}catch(...){process_owner_active=false;throw;}
    std::unique_lock<std::mutex> lock(mutex_); started_.wait(lock,[this]{return ready_;});
    if(startup_error_){lock.unlock();thread_.join();process_owner_active=false;std::rethrow_exception(startup_error_);}
}
HtpOwner::~HtpOwner() {
    { std::lock_guard<std::mutex> lock(mutex_); stopping_=true; }
    cv_.notify_all(); space_.notify_all(); thread_.join();
    process_owner_active.store(false,std::memory_order_release);
}
std::future<StagedResult> HtpOwner::Submit(GraphRequest r,std::shared_ptr<const std::atomic_bool> revoked) {
    return Enqueue(std::move(r),std::move(revoked),{});
}
std::pair<StagedResult,StagedResult> HtpOwner::RunPairedR2(GraphRequest a,GraphRequest b){
    validate_graph(a);validate_graph(b,false,true);
    const auto & s=a.snapshot;
    if(reference_domain()!=ReferenceDomain::CUDA||s.layout.segmented()||s.owner!=b.snapshot.owner||
       !s.owner||s.prefix_epoch!=b.snapshot.prefix_epoch||s.commit_seq!=b.snapshot.commit_seq||
       !a.kv_transaction||!b.kv_transaction||a.id==b.id||a.begin!=s.length||!a.begin||
       a.end!=a.begin+1||a.r_begin||a.r_end!=2||a.fixed_token_replay||
       b.end>a.begin||b.row_count()>JointLimit(b.joint_projection,4)||!b.recovery||b.r_begin!=2||
       b.hidden.size()!=size_t(b.row_count())*s.layout.hidden||s.exact_prefix[1]!=a.begin||
       (b.selected.empty()?(s.exact_prefix[3]!=b.begin||s.exact_prefix[2]!=b.begin||b.r_end!=4):!store_.SelectedHistory())||
       !store_.HasNativeStorage())
        throw std::invalid_argument("expected independent CUDA R1/2 + R3/4 frontiers");
    auto old=std::make_shared<StagedResult>();old->request=std::move(b);
    old->status=BackendStatus::CANCELLED;
    auto current=Enqueue(std::move(a),{},old).get();
    return {std::move(current),std::move(*old)};
}
std::future<StagedResult> HtpOwner::Enqueue(GraphRequest r,std::shared_ptr<const std::atomic_bool> revoked,
                                            std::shared_ptr<StagedResult> previous) {
    const auto queued=std::chrono::steady_clock::now();
    auto p=std::make_shared<std::promise<StagedResult>>(); auto f=p->get_future();
    std::lock_guard<std::mutex> lock(mutex_);
    if(stopping_ || commands_.size()>=capacity_) { StagedResult x; x.request=r; x.status=BackendStatus::BACKPRESSURE; p->set_value(x); return f; }
    commands_.push_back({[this,p,r=std::move(r),queued,revoked=std::move(revoked),previous=std::move(previous)]() mutable {
        const auto queue_wait=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-queued).count();
        StagedResult x; x.request=r;
        {
            std::lock_guard<std::mutex> guard(mutex_);
            if(open_) { x.status=BackendStatus::UNAVAILABLE; p->set_value(x); return; }
        }
        if(r.device_generation!=generation()) { x.status=BackendStatus::STALE_GENERATION; p->set_value(x); return; }
        if(store_.IsCancelled(r)) { x.status=BackendStatus::CANCELLED; p->set_value(x); return; }
        try {
            if(previous){
                auto & old=previous->request;
                if(old.device_generation!=generation()||store_.IsCancelled(old)||!store_.BeginPrimary(old)||
                   !store_.ResolvePrimary(old,backend_->ResidentRows(old))){
                    x.status=BackendStatus::STALE_GENERATION;p->set_value(std::move(x));return;
                }
            }
            double prepare_ms=0;
            if(!store_.BeginPrimary(r)){
                x.status=BackendStatus::STALE_GENERATION;p->set_value(std::move(x));return;
            }
            if(reference_domain()==ReferenceDomain::CUDA&&!r.read_set.empty()&&!r.SnapshotSize()&&!r.modules){
                const auto started=std::chrono::steady_clock::now();
                if(!store_.ResolvePrimary(r,backend_->ResidentRows(r))){
                    x.status=BackendStatus::STALE_GENERATION;p->set_value(std::move(x));return;
                }
                prepare_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
            }
            x=backend_->ExecuteAdmitted(r,[this,&r,&revoked,&previous]{
                std::lock_guard<std::mutex> lock(mutex_);
                return stopping_||(revoked&&revoked->load())||store_.IsCancelled(r)||
                       (previous&&store_.IsCancelled(previous->request));
            },previous.get());
            x.prepare_ms+=prepare_ms;
            if(r.device_append&&x.device_published&&x.status==BackendStatus::OK&&x.staging_visible)
                store_.ConfirmAppend(r);
        } catch(...) { x.status=BackendStatus::SYNC_FAIL; }
        {
            std::lock_guard<std::mutex> guard(mutex_); ++submitted_;
            if(x.status==BackendStatus::SYNC_FAIL) { ++sync_fail_; open_=true; }
            if(x.status==BackendStatus::TIMEOUT) { ++timeout_; open_=true; }
        }
        x.queue_wait_ms=queue_wait;p->set_value(std::move(x));
    }}); cv_.notify_one(); return f;
}
std::future<CommitStatus> HtpOwner::Commit(StagedResult r) {
    auto p=std::make_shared<std::promise<CommitStatus>>(); auto f=p->get_future();
    std::unique_lock<std::mutex> lock(mutex_);
    // Caller is a coordinator/worker, never the owner. A bounded reserved channel gives backpressure.
    if(std::this_thread::get_id()==thread_id()) throw std::logic_error("recursive HTP completion");
    space_.wait(lock,[this]{return completions_.empty() || stopping_;});
    if(stopping_) {p->set_value(CommitStatus::Cancelled);return f;}
    completions_.push_back({[this,p,r=std::move(r)]() mutable {
        try {
            const auto status=store_.Commit(r,generation());
            r.request.modules.reset();
            p->set_value(status);
        } catch(...) {p->set_exception(std::current_exception());}
    }}); cv_.notify_one(); return f;
}
std::future<bool> HtpOwner::Control(std::function<void(KvManager &)> fn) {
    auto p=std::make_shared<std::promise<bool>>();auto f=p->get_future();
    std::unique_lock<std::mutex> lock(mutex_);
    if(std::this_thread::get_id()==thread_id()) throw std::logic_error("recursive HTP control");
    space_.wait(lock,[this]{return controls_.empty() || stopping_;});
    if(stopping_) {p->set_value(false);return f;}
    controls_.push_back({[this,p,fn=std::move(fn)]{try{fn(store_);p->set_value(true);}catch(...){p->set_exception(std::current_exception());}}});
    cv_.notify_one(); return f;
}
std::future<bool> HtpOwner::Reset() {
    return Control([this](KvManager & s){
        const auto next=++process_generation;
        // Reset synchronously fences the previous generation before admitting another graph.
        if(!backend_->Reset(next)) throw std::runtime_error("backend reset failed");
        s.InvalidatePrefix(0); generation_.store(next,std::memory_order_release);
        std::lock_guard<std::mutex> lock(mutex_); open_=false;
    });
}
OwnerStats HtpOwner::Stats() const {std::lock_guard<std::mutex> lock(mutex_);return {submitted_,sync_fail_,timeout_,generation(),open_};}
void HtpOwner::Run() {
    try{backend_->BindOwner(std::this_thread::get_id());if(!backend_->Reset(generation()))throw std::runtime_error("HTP initialization failed");store_.BindWriter(std::this_thread::get_id());
        store_.BindNativeStorage(backend_->NativeStorage(),backend_->NativeTail());}
    catch(...){std::lock_guard<std::mutex> lock(mutex_);startup_error_=std::current_exception();ready_=true;started_.notify_all();return;}
    {std::lock_guard<std::mutex> lock(mutex_); ready_=true;} started_.notify_all();
    for(;;) {
        Task task;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock,[this]{return stopping_ || !controls_.empty() || !completions_.empty() || !commands_.empty();});
            if(stopping_ && controls_.empty() && completions_.empty() && commands_.empty()) break;
            auto & q=!controls_.empty()?controls_:!completions_.empty()?completions_:commands_;
            task=std::move(q.front());q.pop_front();space_.notify_all();
        }
        task.run();
    }
    try{backend_->Shutdown();}catch(...){/* teardown cannot unwind a worker thread */}
}
} // namespace heteroloop
