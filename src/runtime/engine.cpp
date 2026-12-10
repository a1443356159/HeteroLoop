#include "runtime/engine.h"
#include <algorithm>
#include <chrono>

namespace heteroloop {
HeteroLoopRuntime::HeteroLoopRuntime(Profile p,std::unique_ptr<ExecutionBackend> htp,std::unique_ptr<ExecutionBackend> gpu,RuntimeConfig config)
    :profile_(p),config_(config),coordinator_thread_(std::this_thread::get_id()),memory_(config.mem_available),coordinator_(p,config.flags) {
    const auto kv_bytes=uint64_t(config.capacity)*config.words_per_layer*24*4*2;
    for(const auto & entry:{std::pair<std::string,uint64_t>{"kv.master",kv_bytes},{"hidden.pool",config.hidden_pool_bytes}}) {
        auto lease=memory_.Reserve(entry.first,entry.second);if(!lease)throw std::runtime_error("RESOURCE_EXHAUSTED");resident_.push_back(*lease);
    }
    kv_=std::make_unique<KvStore>(config.capacity,config.words_per_layer);
    pool_=std::make_unique<HiddenStatePool>(config.hidden_pool_bytes);
    htp_=std::make_unique<HtpOwner>(std::move(htp),*kv_);
    gpu_=std::make_unique<AdrenoWorker>(std::move(gpu),*htp_,*pool_);
    session_=std::make_unique<InferenceSession>(*htp_,*kv_);
}
HeteroLoopRuntime::~HeteroLoopRuntime() {
    if(pending_)gpu_->Cancel(pending_->job);
    PollCompletion(true);
    gpu_.reset(); // drain/fence GPU and its owner completions before destroying the owner
    for(const auto & c:checkpoints_)pool_->Release(c.second.lease);
    htp_.reset();for(auto l:resident_)memory_.Release(l,true);
}
void HeteroLoopRuntime::CheckCoordinator() const {if(std::this_thread::get_id()!=coordinator_thread_)throw std::logic_error("coordinator writer thread");}
EventDisposition HeteroLoopRuntime::SubmitAgentEvent(const AgentEvent & e) {
    CheckCoordinator();auto status=coordinator_.agent.SubmitAgentEvent(e);if(status!=EventDisposition::Accepted)return status;
    session_id_=e.session_id;
    if(e.kind==AgentEventKind::Cancel||e.kind==AgentEventKind::Close){Cancel();return status;}
    const bool deep=e.stage==AgentStage::PLANNING||e.stage==AgentStage::RESULT_REASONING||e.stage==AgentStage::TOOL_WAIT;
    coordinator_.debt.SetDemand(!config_.flags.demand_admission||deep);
    if(deep)coordinator_.debt.RequireStrict();
    Tick(e.monotonic_us/1000.0,true);return status;
}
StepOutput HeteroLoopRuntime::AdvanceStep(int32_t token,RouterInput input) {
    CheckCoordinator();PollCompletion();
    if(cancelled_)return {StepStatus::Cancelled,0,0,{}};
    if(config_.flags.profile_only)return {StepStatus::Blocked,0,0,{}};
    if(memory_.urgent())return {StepStatus::Blocked,0,0,{}};
    auto s=kv_->AcquireSnapshot();input.position=s.length;input.stage=coordinator_.agent.stage();input.qos=coordinator_.qos.tier();input.pending_debt=coordinator_.debt.pending_rounds();
    const auto decision=coordinator_.PlanStep(input);
    if(!decision.decode_allowed)return {StepStatus::Blocked,0,0,{}};
    const auto mode=input.features.calibrated_low_risk&&!input.features.protected_slot&&input.stage!=AgentStage::PLANNING&&input.stage!=AgentStage::RESULT_REASONING?ReadMode::BEST_AVAILABLE:ReadMode::STRICT_RECOVERY;
    auto out=session_->AdvanceStep({session_id_,s.prefix_epoch,s.length},token,decision.target_out_depth,mode,input.features.calibrated_low_risk);
    if(out.status!=StepStatus::Produced)return out;
    tokens_.push_back(token);
    if(decision.target_out_depth<4) {
        if(decision.target_out_depth<decision.target_kv_depth) {
            auto lease=pool_->Reserve(s.prefix_epoch);if(lease){pool_->Write(*lease,out.result.hidden);checkpoints_.emplace(s.length,Checkpoint{*lease,decision.target_out_depth,out.result.hidden.size()});}
            coordinator_.debt.Register(s.length,decision.target_out_depth,decision.target_kv_depth,s.prefix_epoch,mode,now_,now_+1000);
        }
        htp_->Control([p=s.length,d=decision.target_out_depth](KvStore & kv){for(unsigned q=d+1;q<=4;++q)kv.Materialize(p,p+1,q);}).get();
        coordinator_.debt.SetDemand(!config_.flags.demand_admission||input.stage!=AgentStage::FINAL_RESPONSE||input.future_demand_probability>=0.5);
    }
    return out;
}
GraphRequest HeteroLoopRuntime::RecoveryRequest(unsigned begin,unsigned end) {
    GraphRequest r;r.id=++next_job_;r.begin=begin;r.end=end;r.device_generation=htp_->generation();
    const auto i=checkpoints_.find(begin);
    if(i==checkpoints_.end())throw std::runtime_error("checkpoint unavailable");
    r.r_begin=i->second.depth;r.recovery=true;r.skip_tok_embd=true;r.skip_lm_head=true;
    for(unsigned p=begin;p<end;++p){const auto & c=checkpoints_.at(p);if(c.depth!=r.r_begin)throw std::runtime_error("incompatible checkpoints");auto hidden=pool_->Read(c.lease);hidden.resize(c.words);r.hidden.insert(r.hidden.end(),hidden.begin(),hidden.end());}
    return kv_->Freeze(std::move(r));
}
GraphRequest HeteroLoopRuntime::RepairRequest(unsigned begin,unsigned end) {
    const auto i=checkpoints_.find(begin);auto s=kv_->AcquireSnapshot();GraphRequest r;
    if(i!=checkpoints_.end()&&strict_slot(s.slots[begin][i->second.depth-1]))r=RecoveryRequest(begin,end);
    else {
        // Replay fixed committed token inputs. Never sample or emit a second output/tool call.
        r.id=++next_job_;r.begin=begin;r.end=end;r.device_generation=htp_->generation();
        for(unsigned p=begin;p<end;++p)r.tokens.push_back(tokens_.at(p));
        r=kv_->Freeze(std::move(r));
    }
    return r;
}
bool HeteroLoopRuntime::Repair(unsigned begin,unsigned end,bool strict) {
    (void)strict;auto r=RepairRequest(begin,end);
    auto result=htp_->Submit(r).get();
    if(htp_->Commit(result).get()!=CommitStatus::Committed)return false;
    const auto i=checkpoints_.find(begin);
    if(i!=checkpoints_.end()){pool_->Release(i->second.lease);checkpoints_.erase(i);}
    return true;
}
BarrierDecision HeteroLoopRuntime::EnsureRead(const ReadContract & contract,double blocked_ms,double hard) {
    CheckCoordinator();PollCompletion();if(cancelled_)return {BarrierAction::Blocked,0,0};auto decision=coordinator_.barrier.Check(kv_->AcquireSnapshot(),contract,blocked_ms,hard);
    if(decision.action!=BarrierAction::HtpCatchUp)return decision;
    if(pending_){gpu_->Cancel(pending_->job);PollCompletion(true);}
    if(htp_pending_)PollCompletion(true);
    for(unsigned p=decision.first_gap;p<contract.end;++p) {
        if(strict_slot(kv_->AcquireSnapshot().slots[p][contract.round-1]))continue;
        if(!Repair(p,p+1,true))return {BarrierAction::Blocked,p,decision.debt};
    }
    ReconcileDebt();return coordinator_.barrier.Check(kv_->AcquireSnapshot(),contract,blocked_ms,hard);
}
void HeteroLoopRuntime::ReconcileDebt(){
    const auto s=kv_->AcquireSnapshot();
    for(const auto & j:coordinator_.debt.jobs()) {
        if(j.state==DebtState::COMPLETED_EXACT||j.state==DebtState::CANCELLED_REUSED||j.state==DebtState::DISPATCHED_GPU||j.state==DebtState::DISPATCHED_HTP||s.exact_prefix[j.target_depth-1]<j.end)continue;
        if(j.state!=DebtState::READY_COALESCED)coordinator_.debt.Transition(j.id,DebtState::READY_COALESCED);
        coordinator_.debt.Transition(j.id,DebtState::DISPATCHED_HTP);coordinator_.debt.Advance(j.id,j.end,true);
    }
}
void HeteroLoopRuntime::ObserveResources(const ResourceSample & sample) {
    CheckCoordinator();memory_.SetAvailable(sample.mem_available);
    last_idle_=!sample.foreground_active&&sample.probe_known;
    const auto tier=coordinator_.qos.Update(sample);gpu_->SetQoS(tier,last_idle_);
    // Workspace leases stay charged until the device fence is observed, including URGENT/cancel.
    if(tier==QoS::URGENT&&pending_)gpu_->Cancel(pending_->job);
    Tick(sample.now_ms,true);
}
void HeteroLoopRuntime::PollCompletion(bool wait) {
    if(htp_pending_) {
        auto & h=*htp_pending_;
        if(!h.committed&&(wait||h.staged.wait_for(std::chrono::milliseconds(0))==std::future_status::ready))h.committed=htp_->Commit(h.staged.get());
        if(h.committed&&(wait||h.committed->wait_for(std::chrono::milliseconds(0))==std::future_status::ready)) {
            const auto committed=h.committed->get();
            if(committed==CommitStatus::Committed){
                coordinator_.debt.Advance(h.job,h.end,true);
                for(unsigned p=h.begin;p<h.end;++p){auto i=checkpoints_.find(p);if(i!=checkpoints_.end()){pool_->Release(i->second.lease);checkpoints_.erase(i);}}
            }else coordinator_.debt.Transition(h.job,cancelled_?DebtState::CANCELLED_REUSED:DebtState::READY_COALESCED);
            htp_pending_.reset();
        }
    }
    if(!pending_)return;
    if(!wait&&pending_->future.wait_for(std::chrono::milliseconds(0))!=std::future_status::ready)return;
    auto completion=pending_->future.get();const auto id=pending_->job;
    const auto & jobs=coordinator_.debt.jobs();auto job=std::find_if(jobs.begin(),jobs.end(),[id](const RecoveryJob & j){return j.id==id;});
    if(job!=jobs.end()&&(job->state==DebtState::DISPATCHED_GPU||job->state==DebtState::DISPATCHED_HTP)) {
        if(completion.commit==CommitStatus::Committed)coordinator_.debt.Advance(id,pending_->end,false);
        else coordinator_.debt.Transition(id,cancelled_?DebtState::CANCELLED_REUSED:DebtState::READY_COALESCED);
    }
    memory_.Release(pending_->memory,true);pending_.reset();
}
void HeteroLoopRuntime::Tick(double now,bool event) {
    CheckCoordinator();now_=now;PollCompletion();ReconcileDebt();if(cancelled_||pending_||htp_pending_||!coordinator_.EpochDue(now,event))return;
    auto s=kv_->AcquireSnapshot();auto job=coordinator_.debt.Next(s.exact_prefix[3],now);if(!job)return;
    AdmissionContext ctx;ctx.now_ms=now;ctx.qos=coordinator_.qos.tier();ctx.strict=job->policy==ReadMode::STRICT_RECOVERY;
    ctx.idle=last_idle_;ctx.allow_b8=config_.allow_b8;ctx.context_length=s.length;
    ctx.tool_wait=coordinator_.agent.stage()==AgentStage::TOOL_WAIT;ctx.htp_busy=!ctx.tool_wait;ctx.deep_demand=ctx.tool_wait||coordinator_.agent.stage()==AgentStage::RESULT_REASONING||coordinator_.agent.stage()==AgentStage::TOOL_CALL;
    const auto plan=coordinator_.PlanRecovery(*job,ctx);
    if(plan.action==Affinity::DROP_TO_REUSE){coordinator_.debt.Transition(job->id,DebtState::REUSE_DORMANT);return;}
    if(plan.action==Affinity::DEFER_HOLD)return;
    const unsigned end=std::min(job->end,job->begin+plan.batch);
    if(plan.action==Affinity::HTP_REPAIR){
        coordinator_.debt.Transition(job->id,DebtState::DISPATCHED_HTP);
        htp_pending_=HtpPending{job->id,job->begin,end,htp_->Submit(RepairRequest(job->begin,end)),{}};
        return;
    }
    auto memory=memory_.Reserve("gpu.batch."+std::to_string(job->id),(end-job->begin)*24*config_.words_per_layer*2*2);
    auto hidden=pool_->Reserve(s.prefix_epoch);
    if(!memory||!hidden){if(memory)memory_.Release(*memory,true);if(hidden)pool_->Release(*hidden);return;}
    auto request=RecoveryRequest(job->begin,end);request.id=job->id;request.idle_evidence=last_idle_;request.allow_b8=config_.allow_b8;pool_->Write(*hidden,request.hidden);
    coordinator_.debt.Transition(job->id,DebtState::DISPATCHED_GPU);memory_.Fence(*memory);
    pending_=Pending{job->id,end,*memory,gpu_->Submit(std::move(request),*hidden)};
}
void HeteroLoopRuntime::Cancel(){
    CheckCoordinator();cancelled_=true;session_->Cancel();if(pending_)gpu_->Cancel(pending_->job);
    for(const auto & j:coordinator_.debt.jobs())if(j.state==DebtState::REGISTERED||j.state==DebtState::READY_COALESCED||j.state==DebtState::REUSE_DORMANT)coordinator_.debt.Transition(j.id,DebtState::CANCELLED_REUSED);
}
bool HeteroLoopRuntime::ResetBackend(){
    CheckCoordinator();if(pending_)gpu_->Cancel(pending_->job);PollCompletion(true);
    if(!htp_->Reset().get())return false;
    coordinator_.debt.InvalidatePrefix(kv_->AcquireSnapshot().prefix_epoch);
    for(const auto & c:checkpoints_)pool_->Release(c.second.lease);
    checkpoints_.clear();
    return true;
}
} // namespace heteroloop
