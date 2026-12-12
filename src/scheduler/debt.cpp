#include "scheduler/debt.h"
#include <algorithm>
#include <limits>

namespace heteroloop {
uint64_t SpanDebtQueue::Register(unsigned p,unsigned c,unsigned t,uint64_t epoch,ReadMode mode,double now,double deadline) {
    if(!c||c>=t||t>4||p>=2048)throw std::invalid_argument("debt coordinates");
    for(const auto & j:jobs_)if(j.prefix_epoch==epoch&&p>=j.begin&&p<j.end) {
        if(j.current_depth==c&&j.target_depth==t&&j.policy==mode)return j.id;
        throw std::logic_error("overlapping debt");
    }
    if(policy_.span_coalescing&&!jobs_.empty()) {
        auto & j=jobs_.back();
        if(j.end==p&&j.end-j.begin<policy_.max_span_len&&j.current_depth==c&&j.target_depth==t&&j.prefix_epoch==epoch&&j.policy==mode&&
           (j.state==DebtState::REGISTERED||j.state==DebtState::READY_COALESCED||j.state==DebtState::REUSE_DORMANT)) {
            ++j.end;j.deadline_ms=std::min(j.deadline_ms,deadline);++j.revision;return j.id;
        }
    }
    jobs_.push_back({next_++,1,epoch,p,p+1,c,t,mode,deadline,now,1,DebtState::REGISTERED});return jobs_.back().id;
}
RecoveryJob & SpanDebtQueue::Find(uint64_t id){for(auto & j:jobs_)if(j.id==id)return j;throw std::out_of_range("debt job");}
void SpanDebtQueue::SetPriority(uint64_t id,int priority){auto & j=Find(id);j.priority=priority;++j.revision;}
void SpanDebtQueue::Transition(uint64_t id,DebtState n) {
    auto & j=Find(id);auto s=j.state;bool legal=false;
    switch(s){
    case DebtState::REGISTERED:legal=n==DebtState::READY_COALESCED||n==DebtState::REUSE_DORMANT||n==DebtState::CANCELLED_REUSED;break;
    case DebtState::REUSE_DORMANT:legal=n==DebtState::READY_COALESCED||n==DebtState::CANCELLED_REUSED;break;
    case DebtState::READY_COALESCED:legal=n==DebtState::DISPATCHED_GPU||n==DebtState::DISPATCHED_HTP||n==DebtState::REUSE_DORMANT||n==DebtState::CANCELLED_REUSED;break;
    case DebtState::DISPATCHED_GPU:case DebtState::DISPATCHED_HTP:legal=n==DebtState::READY_COALESCED||n==DebtState::COMPLETED_APPROX||n==DebtState::COMPLETED_EXACT||n==DebtState::CANCELLED_REUSED;break;
    case DebtState::COMPLETED_APPROX:legal=n==DebtState::READY_COALESCED;break;
    case DebtState::COMPLETED_EXACT:case DebtState::CANCELLED_REUSED:break;
    }
    if(!legal)throw std::logic_error("illegal debt transition");
    j.state=n;++j.revision;
}
void SpanDebtQueue::SetDemand(bool deep){for(auto & j:jobs_) {
    if(deep&&(j.state==DebtState::REUSE_DORMANT||j.state==DebtState::REGISTERED||(j.state==DebtState::COMPLETED_APPROX&&j.policy==ReadMode::STRICT_RECOVERY))){j.state=DebtState::READY_COALESCED;++j.revision;}
    if(!deep&&(j.state==DebtState::REGISTERED||j.state==DebtState::READY_COALESCED)){j.state=DebtState::REUSE_DORMANT;++j.revision;}
}}
void SpanDebtQueue::InvalidatePrefix(uint64_t epoch){for(auto & j:jobs_)if(j.prefix_epoch!=epoch){j.state=DebtState::CANCELLED_REUSED;++j.revision;}}
void SpanDebtQueue::RequireStrict(){for(auto & j:jobs_) {
    if(j.state==DebtState::COMPLETED_EXACT||j.state==DebtState::CANCELLED_REUSED)continue;
    j.policy=ReadMode::STRICT_RECOVERY;
    if(j.state==DebtState::COMPLETED_APPROX||j.state==DebtState::REUSE_DORMANT||j.state==DebtState::REGISTERED)j.state=DebtState::READY_COALESCED;
    ++j.revision;
}}
std::optional<RecoveryJob> SpanDebtQueue::Next(unsigned frontier,double now) const {
    std::optional<RecoveryJob> best;double score=-std::numeric_limits<double>::infinity();
    for(const auto & j:jobs_) {
        if(j.state!=DebtState::READY_COALESCED)continue;
        if(policy_.monotonic_closure&&j.policy==ReadMode::STRICT_RECOVERY&&j.begin>frontier)continue;
        const double value=(now>=j.deadline_ms?1e6:0)+j.priority*1000+j.expected_gain*10+(now-j.created_ms)*0.1-j.deadline_ms;
        const bool strict=policy_.monotonic_closure&&j.policy==ReadMode::STRICT_RECOVERY;
        const bool previous_strict=policy_.monotonic_closure&&best&&best->policy==ReadMode::STRICT_RECOVERY;
        if(!best||(strict&&!previous_strict)||(strict&&previous_strict&&(j.begin<best->begin||(j.begin==best->begin&&value>score)))||(!strict&&!previous_strict&&value>score)){best=j;score=value;}
    }return best;
}
void SpanDebtQueue::Advance(uint64_t id,unsigned end,bool exact){
    auto & j=Find(id);
    if((j.state!=DebtState::DISPATCHED_GPU&&j.state!=DebtState::DISPATCHED_HTP)||end<=j.begin||end>j.end)throw std::logic_error("debt completion range");
    if(end==j.end)Transition(id,exact?DebtState::COMPLETED_EXACT:DebtState::COMPLETED_APPROX);
    else {
        // Keep the completed prefix addressable. A later Strict barrier can
        // reopen approximate work, and a source rewrite can invalidate it.
        auto prefix=j;
        prefix.id=next_++;prefix.end=end;++prefix.revision;
        prefix.state=exact?DebtState::COMPLETED_EXACT:DebtState::COMPLETED_APPROX;
        j.begin=end;Transition(id,DebtState::READY_COALESCED);
        jobs_.push_back(prefix);
    }
}
void SpanDebtQueue::Reconcile(const Snapshot & s){
    // Split only on changed frontiers. In-flight spans keep their original
    // ticket and coordinates until completion is observed.
    std::vector<RecoveryJob> updated;
    for(const auto & j:jobs_){
        if(j.prefix_epoch!=s.prefix_epoch||j.state==DebtState::CANCELLED_REUSED||
           j.state==DebtState::DISPATCHED_GPU||j.state==DebtState::DISPATCHED_HTP){
            updated.push_back(j);
            continue;
        }
        unsigned p=j.begin;
        while(p<j.end){
            auto part=j;
            if(p!=j.begin)part.id=next_++;
            part.begin=p;
            unsigned depth=0;
            while(depth<j.target_depth&&s.exact_prefix[depth]>p)++depth;
            if(depth)part.end=std::min(j.end,s.exact_prefix[depth-1]);
            if(depth==j.target_depth)part.state=DebtState::COMPLETED_EXACT;
            else if(j.state==DebtState::COMPLETED_EXACT||
                    (j.state==DebtState::COMPLETED_APPROX&&j.policy==ReadMode::STRICT_RECOVERY&&
                     !policy_.allow_calibrated_gpu_strict))part.state=DebtState::READY_COALESCED;
            if(j.policy==ReadMode::STRICT_RECOVERY||depth>j.current_depth)part.current_depth=depth;
            if(part.begin!=j.begin||part.end!=j.end||part.current_depth!=j.current_depth||part.state!=j.state)++part.revision;
            updated.push_back(part);
            p=part.end;
        }
    }
    jobs_.swap(updated);
}
unsigned SpanDebtQueue::pending_rounds() const {unsigned n=0;for(const auto & j:jobs_)if(j.state!=DebtState::CANCELLED_REUSED&&j.state!=DebtState::COMPLETED_EXACT&&j.state!=DebtState::COMPLETED_APPROX)n+=(j.end-j.begin)*(j.target_depth-j.current_depth);return n;}
} // namespace heteroloop
