#include "runtime/session.h"
#include <algorithm>
#include <cmath>
#include <chrono>

namespace heteroloop {
namespace {
using Timer=std::chrono::steady_clock;
double Since(Timer::time_point t){return std::chrono::duration<double,std::milli>(Timer::now()-t).count();}
struct CancelPending {
    KvManager & store;GraphRequest request;
    CancelPending(KvManager & s,const GraphRequest & r):store(s){Reset(r);}
    void Reset(const GraphRequest & r){request.kv_transaction=r.kv_transaction;}
    ~CancelPending(){store.Cancel(request);}
};
bool Finite(const std::vector<float> & v){return !v.empty()&&std::all_of(v.begin(),v.end(),[](float f){return std::isfinite(f);});}
// Keep the scalar reference order for threshold ties. The parallel FP64
// reduction otherwise changes only the order of the softmax moment sums.
double ReferenceEntropy(const std::vector<float> & logits){
    const double maximum=*std::max_element(logits.begin(),logits.end());
    double sum=0,weighted=0;
    for(double z:logits){
        const double e=std::exp(z-maximum);
        sum+=e;weighted+=e*(z-maximum);
    }
    return std::log(sum)-weighted/sum;
}
}
std::optional<int32_t> GreedyTop1(const float * logits,size_t n){
    if(!logits||!n||n>INT32_MAX)return {};
    int32_t best=0;
    float maximum=logits[0];
    for(size_t i=0;i<n;++i){
        const float value=logits[i];
        if(!std::isfinite(value))return {};
        if(value>maximum){maximum=value;best=int32_t(i);}
    }
    return best;
}
std::optional<StepOutput> InferenceSession::Cached(const StepKey & key,int32_t input) const {
    const auto old=committed_.find(key);if(old==committed_.end())return {};
    const auto & r=old->second;if(r.input!=input)throw std::invalid_argument("committed token input mismatch");
    StagedResult result;result.request.begin=key.position;result.request.end=key.position+1;result.request.r_end=r.depth;
    result.reference_domain=r.domain;result.features=r.features;
    return StepOutput{StepStatus::Produced,r.next,r.seq,std::move(result)};
}
StagedResult InferenceSession::RunPrepared(GraphRequest r,const R2Launch & launch) {
    try{return launch&&r.preview_r3?launch(r):owner_.Submit(r).get();}catch(...){store_.Cancel(r);throw;}
}
StepOutput InferenceSession::Finish(const StepKey & key,int32_t input,StagedResult x,bool retry_conflict) {
    CancelPending cancel{store_,x.request};
    if(cancelled_)return {StepStatus::Cancelled,0,0,{}};
    const auto sampling=Timer::now();
    const auto top=GreedyTop1(x.logits.data(),x.logits.size());
    if(x.status!=BackendStatus::OK||!top)return {StepStatus::Error,0,0,std::move(x)};
    const int32_t sampled=*top;
    const auto publication=Timer::now();
    x.decode.sampling=std::chrono::duration<double,std::milli>(publication-sampling).count();
    const auto status=owner_.Commit(x).get();
    x.publish_ms=Since(publication);
    if(status!=CommitStatus::Committed){
        if(status==CommitStatus::Cancelled)return {StepStatus::Cancelled,0,0,{}};
        return {retry_conflict&&(status==CommitStatus::Conflict||status==CommitStatus::StaleGeneration)?StepStatus::Blocked:StepStatus::Error,0,0,{}};
    }
    const auto receipt=store_.Receipt(x.request);
    if(!receipt||receipt->status!=CommitStatus::Committed)throw std::logic_error("missing KV commit receipt");
    committed_.emplace(key,Receipt{input,sampled,receipt->commit_seq,x.request.r_end,x.features,x.reference_domain});
    x.request.snapshot_slices.reset();x.request.snapshot_rows.reset();x.request.snapshot_reservation.reset();x.request.kv_transaction.reset();
    if(x.request.modules){
        x.host_reservation=x.request.modules->charge;
        x.request.modules.reset();
    }
    return {StepStatus::Produced,sampled,receipt->commit_seq,std::move(x)};
}
StepOutput InferenceSession::AdvanceModules(const StepKey & key,int32_t input,unsigned first,TokenExitPolicy guard,
    const std::function<void(const StagedResult &,const TokenExitDecision &)> & trace,
    const std::function<bool()> & admitted,const std::function<bool(const ReadContract &)> & restore){
    if(auto old=Cached(key,input))return *old;
    const auto l=store_.layout();
    if(!l.segmented()||!first||first>l.loops)throw std::invalid_argument("segmented step depth");
    StagedResult previous;CancelPending cancel{store_,previous.request};
    for(unsigned d=first;d<=l.loops;++d){
        if(cancelled_)return {StepStatus::Cancelled,0,0,{}};
        if(!admitted())return {StepStatus::Blocked,0,0,{}};
        const auto s=store_.AcquireSnapshot();
        if(s.length!=key.position||s.prefix_epoch!=key.epoch)return {StepStatus::Blocked,0,0,{}};
        if(!l.last()&&s.exact_prefix[d-1]<s.length){
            ReadContract read;read.round=d;read.end=s.length;read.prefix_epoch=key.epoch;
            if(!restore(read)||!admitted())return {StepStatus::Blocked,0,0,{}};
        }
        GraphRequest r;r.id=next_id_++;r.begin=key.position;r.end=r.begin+1;r.tokens={input};
        r.r_end=d;r.device_generation=owner_.generation();ConfigureGraph(r,policy_);
        auto ticket=store_.PrepareModule(std::move(r),ModuleTask::Decode,guard,d==first?nullptr:&previous);
        if(!ticket)return {StepStatus::Blocked,0,0,{}};
        cancel.Reset(*ticket);
        auto result=RunPrepared(std::move(*ticket));
        if(result.status!=BackendStatus::OK||!result.staging_visible)return {StepStatus::Error,0,0,{}};
        result.graph_compute_ms+=previous.graph_compute_ms;result.elapsed_ms+=previous.elapsed_ms;
        result.backend_wall_ms+=previous.backend_wall_ms;result.queue_wait_ms+=previous.queue_wait_ms;
        result.admission_wait_ms+=previous.admission_wait_ms;result.admission_probe_ms+=previous.admission_probe_ms;
        const auto decision=!guard.enabled?TokenExitDecision{true,"planned_depth"}:
            d==l.loops?TokenExitDecision{true,"max_depth"}:CheckTokenConfidence(guard,result.features,key.position,d);
        if(trace)trace(result,decision);
        if(decision.exit)return Finish(key,input,std::move(result),true);
        previous=std::move(result);
    }
    return {StepStatus::Error,0,0,{}};
}
StepOutput InferenceSession::AdvanceStep(const StepKey & key,int32_t input,unsigned depth,ReadMode mode,bool calibrated,const R2Launch & launch) {
    if(auto old=Cached(key,input))return *old;
    if(cancelled_)return {StepStatus::Cancelled,0,0,{}};
    ReadContract contract;contract.end=key.position;contract.round=depth;contract.prefix_epoch=key.epoch;contract.mode=mode;contract.low_risk_calibrated=calibrated;
    contract.allow_cross_backend=policy_.allow_calibrated_gpu_strict;
    GraphRequest r;r.id=next_id_++;r.begin=key.position;r.end=key.position+1;r.r_end=depth;r.tokens={input};r.device_generation=owner_.generation();
    ConfigureGraph(r,policy_);r.export_features=policy_.token_safety_guard;
    r.preview_r3=launch&&depth==2;
    const auto prepare=Timer::now();
    auto view=store_.AcquireRead(std::move(r),contract,policy_,true);
    if(!view.request)return {StepStatus::Blocked,0,0,{}};
    const auto duration=Since(prepare);
    auto x=RunPrepared(std::move(*view.request),launch);x.prepare_ms+=duration;
    return Finish(key,input,std::move(x));
}
StepOutput InferenceSession::AdvanceAdaptiveStep(const StepKey & key,int32_t input,const TokenExitPolicy & exit_policy,bool allow_early_exit,
    const std::function<void(const StagedResult &,const TokenExitDecision &)> & trace,const std::function<bool()> & admitted,
    const std::function<bool(const ReadContract &)> & repair_history,const R2Launch & launch) {
    if(auto old=Cached(key,input))return *old;
    if(cancelled_)return {StepStatus::Cancelled,0,0,{}};
    exit_policy.Validate();if(!exit_policy.enabled)throw std::invalid_argument("token exit policy disabled");
    if(admitted&&!admitted())return {StepStatus::Blocked,0,0,{}};
    std::shared_ptr<void> charge;
    constexpr uint64_t envelope=4*MiB;
    if(memory_){
        static std::atomic<uint64_t> serial{0};const auto lease=memory_->Reserve("token.staging."+std::to_string(++serial),envelope);
        if(!lease)return {StepStatus::Blocked,0,0,{}};
        charge=std::shared_ptr<void>(new MemoryLease(*lease),[m=memory_](void * p){auto * l=static_cast<MemoryLease *>(p);m->Release(*l,true);delete l;});
    }
    auto strict=policy_;strict.allow_calibrated_gpu_strict=false;
    if(!store_.SelectedHistory())strict.barrier_mode_override="strict";
    auto request=[&](unsigned begin,unsigned end){GraphRequest r;r.id=next_id_++;r.begin=key.position;r.end=key.position+1;
        r.r_begin=begin;r.r_end=end;r.tokens={input};r.device_generation=owner_.generation();ConfigureGraph(r,policy_);
        r.preview_r3=launch&&!begin&&end==2;
        r.export_features=true;r.current_round_features=true;r.export_attention_probe=exit_policy.max_far_attention.has_value();return r;};
    ReadContract contract;contract.end=key.position;contract.round=allow_early_exit?exit_policy.min_depth:4;contract.prefix_epoch=key.epoch;
    if(store_.SelectedHistory())contract.mode=ReadMode::SELECTED_HISTORY;
    auto preparing=Timer::now();
    auto view=store_.AcquireRead(request(0,contract.round),contract,strict,true);
    double prepare_ms=Since(preparing);
    auto restore=[&](const KvReadView & blocked){
        if(store_.SelectedHistory()||blocked.decision.action!=BarrierAction::Blocked||!repair_history||cancelled_||
           exit_policy.history_repair=="restart_full"||(admitted&&!admitted()))return false;
        auto needed=contract;
        if(exit_policy.history_repair=="continue_full")needed.round=kRounds;
        return repair_history(needed)&&!cancelled_&&(!admitted||admitted());
    };
    if(!view.request&&restore(view)){
        preparing=Timer::now();view=store_.AcquireRead(request(0,contract.round),contract,strict,true);
        prepare_ms+=Since(preparing);
    }
    if(!view.request)return {StepStatus::Blocked,0,0,{}};
    auto x=RunPrepared(std::move(*view.request),launch);CancelPending cancel{store_,x.request};prepare_ms+=x.prepare_ms;x.prepare_ms=prepare_ms;
    for(;;){
        if(cancelled_||x.status==BackendStatus::CANCELLED)return {StepStatus::Cancelled,0,0,{}};
        const auto deciding=Timer::now();
        if(x.status!=BackendStatus::OK||!Finite(x.logits)||!Finite(x.hidden))return {StepStatus::Error,0,0,{}};
        if(x.decode.gpu_confidence&&std::abs(x.features.logits_entropy-exit_policy.max_entropy)<=1e-8)
            x.features.logits_entropy=ReferenceEntropy(x.logits);
        uint64_t bytes=(x.hidden.size()+x.logits.size()+x.request.hidden.size())*sizeof(float);
        for(const auto & s:x.slices)bytes+=s.data.size()*sizeof(uint16_t);
        if(bytes>envelope/2)return {StepStatus::Error,0,0,{}};
        const auto decision=allow_early_exit?EvaluateTokenExit(exit_policy,x.features,key.position,x.request.r_end):TokenExitDecision{true,"protected_stage"};
        if(trace)trace(x,decision);
        x.decode.decision+=Since(deciding);
        if(decision.exit){x.host_reservation=std::move(charge);return Finish(key,input,std::move(x),true);}
        if(admitted&&!admitted())return {StepStatus::Blocked,0,0,{}};
        auto next=request(x.request.r_end,x.request.r_end+1);next.token_continuation=true;next.skip_tok_embd=true;next.hidden=x.hidden;
        contract.round=next.r_end;
        preparing=Timer::now();
        auto continuation=store_.ContinueToken(next,x,contract,strict,owner_.generation(),true);
        prepare_ms+=Since(preparing);
        // No manager lock is held while the owner repairs history. Retain
        // the unpublished ticket, hidden, slices and snapshot lease. Never
        // rebase a stale ticket onto the new prefix, even after a valid repair.
        if(!continuation.request&&restore(continuation)){
            preparing=Timer::now();continuation=store_.ContinueToken(std::move(next),x,contract,strict,owner_.generation(),true);
            prepare_ms+=Since(preparing);
        }
        if(cancelled_)return {StepStatus::Cancelled,0,0,{}};
        if(!continuation.request){if(trace)trace(x,{false,"history_not_ready_or_changed"});return {StepStatus::Blocked,0,0,{}};}
        auto y=RunPrepared(std::move(*continuation.request));
        auto slices=std::move(x.slices);for(auto & s:y.slices)slices.push_back(std::move(s));y.slices=std::move(slices);
        y.elapsed_ms+=x.elapsed_ms;y.graph_compute_ms+=x.graph_compute_ms;y.backend_wall_ms+=x.backend_wall_ms;
        y.decode.Add(x.decode);
        y.import_ms+=x.import_ms;y.readback_ms+=x.readback_ms;y.workspace_ms+=x.workspace_ms;
        prepare_ms+=y.prepare_ms;y.prepare_ms=prepare_ms;
        y.admission_wait_ms+=x.admission_wait_ms;y.admission_probe_ms+=x.admission_probe_ms;y.queue_wait_ms+=x.queue_wait_ms;
        x=std::move(y);
        cancel.Reset(x.request);
    }
}
} // namespace heteroloop
