#pragma once
#include "runtime/htp_owner.h"
#include "scheduler/barrier.h"
#include "runtime/token_exit.h"
#include <map>

namespace heteroloop {
// Shared by the reference llama_context control and the runtime. First index
// wins ties. Reject any non-finite value, even when it would not win.
std::optional<int32_t> GreedyTop1(const float *,size_t);
struct StepKey {
    std::string session;uint64_t epoch=1;unsigned position=0;
    bool operator<(const StepKey & o) const {return std::tie(session,epoch,position)<std::tie(o.session,o.epoch,o.position);}
};
enum class StepStatus { Produced, Blocked, Cancelled, Error };
struct StepOutput {StepStatus status=StepStatus::Error;int32_t next_token=0;uint64_t commit_seq=0;StagedResult result;};
class InferenceSession {
public:
    // Applies only to the first, still unpublished, R1/2 launch. The session
    // retains control over continuation, sampling and foreground publication.
    using R2Launch=std::function<StagedResult(const GraphRequest &)>;
    InferenceSession(HtpOwner & h,KvManager & s,PolicyConfig p={},std::shared_ptr<PhysicalMemoryLedger> memory={}):owner_(h),store_(s),policy_(std::move(p)),memory_(std::move(memory)){policy_.Validate();}
    StepOutput AdvanceStep(const StepKey &,int32_t input,unsigned depth,ReadMode,bool calibrated=false,const R2Launch & launch={});
    StepOutput AdvanceModules(const StepKey &,int32_t input,unsigned first,TokenExitPolicy,
        const std::function<void(const StagedResult &,const TokenExitDecision &)> &,
        const std::function<bool()> &,const std::function<bool(const ReadContract &)> &);
    StepOutput AdvanceAdaptiveStep(const StepKey &,int32_t,const TokenExitPolicy &,bool allow_early_exit,
        const std::function<void(const StagedResult &,const TokenExitDecision &)> & trace={},
        const std::function<bool()> & admitted={},
        const std::function<bool(const ReadContract &)> & repair_history={},const R2Launch & launch={});
    void Cancel(){cancelled_=true;}
    void DiscardOldReceipts(){committed_.clear();}
    size_t committed_steps() const {return committed_.size();}
private:
    StepOutput Finish(const StepKey &,int32_t,StagedResult,bool retry_conflict=false);
    std::optional<StepOutput> Cached(const StepKey &,int32_t) const;
    StagedResult RunPrepared(GraphRequest,const R2Launch & launch={});
    struct Receipt {int32_t input,next;uint64_t seq;unsigned depth;Features features;ReferenceDomain domain;};
    HtpOwner & owner_;KvManager & store_;bool cancelled_=false;uint64_t next_id_=1;
    PolicyConfig policy_;
    std::shared_ptr<PhysicalMemoryLedger> memory_;
    std::map<StepKey,Receipt> committed_;
};
} // namespace heteroloop
