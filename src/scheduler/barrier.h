#pragma once
#include "runtime/types.h"
#include "runtime/policy.h"

namespace heteroloop {
enum class BarrierAction { Pass, Blocked, HtpCatchUp, StrictTimeout, Conflict };
struct ReadContract {
    unsigned end=0,round=4,slack=4,max_debt=16,max_round_gap=3;
    uint64_t prefix_epoch=1,min_commit_seq=0;
    ReadMode mode=ReadMode::STRICT_RECOVERY;
    bool low_risk_calibrated=false,allow_cross_backend=false,hidden_reference=true;
};
struct BarrierDecision {BarrierAction action=BarrierAction::Blocked;unsigned first_gap=0,debt=0;};
class DemandDrivenCausalBarrier {
public:
    explicit DemandDrivenCausalBarrier(PolicyConfig p={}):policy_(std::move(p)){policy_.Validate();}
    ReadContract Effective(ReadContract) const;
    // Pure, nonblocking evaluation: the owner never waits for its own queued catch-up.
    BarrierDecision Check(const Snapshot &,const ReadContract &,double blocked_ms=0,double hard_deadline_ms=1000) const;
private:
    PolicyConfig policy_;
};
} // namespace heteroloop
