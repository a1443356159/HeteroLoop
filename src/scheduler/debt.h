#pragma once
#include "runtime/types.h"
#include "runtime/policy.h"
#include <optional>

namespace heteroloop {
enum class DebtState { REGISTERED, REUSE_DORMANT, READY_COALESCED, DISPATCHED_GPU, DISPATCHED_HTP, COMPLETED_EXACT, COMPLETED_APPROX, CANCELLED_REUSED };
struct RecoveryJob {
    uint64_t id=0,revision=1,prefix_epoch=1;
    unsigned begin=0,end=0,current_depth=1,target_depth=4;
    ReadMode policy=ReadMode::STRICT_RECOVERY;
    double deadline_ms=0,created_ms=0,expected_gain=1;
    DebtState state=DebtState::REGISTERED;
    int priority=0;
};
class SpanDebtQueue {
public:
    explicit SpanDebtQueue(PolicyConfig p={}):policy_(std::move(p)){policy_.Validate();}
    uint64_t Register(unsigned pos,unsigned completed,unsigned target,uint64_t epoch,ReadMode policy,double now,double deadline);
    void SetDemand(bool deep);
    void RequireStrict();
    void SetPriority(uint64_t id,int priority);
    void InvalidatePrefix(uint64_t epoch);
    void Transition(uint64_t id,DebtState next);
    std::optional<RecoveryJob> Next(unsigned exact_frontier,double now) const;
    const std::vector<RecoveryJob> & jobs() const {return jobs_;}
    void Advance(uint64_t id,unsigned end,bool exact);
    void Reconcile(const Snapshot &);
    unsigned pending_rounds() const;
private:
    PolicyConfig policy_;
    RecoveryJob & Find(uint64_t id);
    uint64_t next_=1;std::vector<RecoveryJob> jobs_;
};
} // namespace heteroloop
