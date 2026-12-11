#pragma once
#include "runtime/htp_owner.h"
#include "scheduler/barrier.h"
#include <map>

namespace heteroloop {
struct StepKey {
    std::string session;uint64_t epoch=1;unsigned position=0;
    bool operator<(const StepKey & o) const {return std::tie(session,epoch,position)<std::tie(o.session,o.epoch,o.position);}
};
enum class StepStatus { Produced, Blocked, Cancelled, Error };
struct StepOutput {StepStatus status=StepStatus::Error;int32_t next_token=0;uint64_t commit_seq=0;StagedResult result;};
class InferenceSession {
public:
    InferenceSession(HtpOwner & h,KvManager & s,PolicyConfig p={}):owner_(h),store_(s),policy_(std::move(p)){policy_.Validate();}
    StepOutput AdvanceStep(const StepKey &,int32_t input,unsigned depth,ReadMode,bool calibrated=false);
    void Cancel(){cancelled_=true;}
    size_t committed_steps() const {return committed_.size();}
private:
    HtpOwner & owner_;KvManager & store_;bool cancelled_=false;uint64_t next_id_=1;
    PolicyConfig policy_;
    std::map<StepKey,StepOutput> committed_;
};
} // namespace heteroloop
