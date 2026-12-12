#include "scheduler/barrier.h"
#include <algorithm>
#include <cmath>

namespace heteroloop {
ReadContract DemandDrivenCausalBarrier::Effective(ReadContract c) const {
    if(policy_.barrier_mode_override=="strict")c.mode=ReadMode::STRICT_RECOVERY;
    // Ablations only relax reads with explicit low-risk evidence. An
    // uncalibrated Strict request must still be able to repair and pass.
    else if(c.low_risk_calibrated){
        if(policy_.barrier_mode_override=="bounded"||policy_.barrier_mode_override=="fixed_lag")c.mode=ReadMode::BOUNDED_APPROX;
        else if(policy_.barrier_mode_override=="best_available")c.mode=ReadMode::BEST_AVAILABLE;
    }
    // Explicit call-site bounds still work with the V1 default policy.
    if(c.slack==4)c.slack=policy_.bounded_slack;
    if(c.max_debt==16)c.max_debt=policy_.bounded_max_debt;
    c.max_round_gap=std::min(c.max_round_gap,policy_.bounded_max_round_gap);
    if(policy_.barrier_mode_override=="fixed_lag")c.slack=policy_.periodic_lag;
    return c;
}
BarrierDecision DemandDrivenCausalBarrier::Check(const Snapshot & s,const ReadContract & requested,double wait,double hard) const {
    if(!std::isfinite(wait)||!std::isfinite(hard)||wait<0||hard<0)
        throw std::invalid_argument("invalid barrier timing");
    const auto c=Effective(requested);
    if(!c.round||c.round>4||c.end>s.length||s.prefix_epoch!=c.prefix_epoch||s.commit_seq<c.min_commit_seq)return {BarrierAction::Conflict,0,0};
    if(s.layout.segmented()){
        // A loop frontier alone cannot certify the independent output block.
        if(c.round!=s.layout.loops||c.mode!=ReadMode::STRICT_RECOVERY||!c.hidden_reference)
            return {BarrierAction::Conflict,0,0};
        if(c.end<=s.full_output_prefix)return {BarrierAction::Pass,c.end,0};
        const auto action=wait>=hard?BarrierAction::StrictTimeout:
            wait>=policy_.strict_escalation_ms?BarrierAction::HtpCatchUp:BarrierAction::Blocked;
        return {action,s.full_output_prefix,c.end-s.full_output_prefix};
    }
    if(c.mode==ReadMode::SELECTED_HISTORY){
        if(s.reference_domain!=ReferenceDomain::CUDA||c.allow_cross_backend||s.length>s.slots.size())
            return {BarrierAction::Conflict,0,0};
        unsigned mixed=0;
        for(unsigned p=0;p<c.end;++p)for(unsigned q=1;q<=c.round;++q){
            const auto & cell=s.slots[p][q-1];
            if(!cell.valid||!cell.version||cell.epoch!=c.prefix_epoch||cell.numeric!=NumericClass::REFERENCE||
               (q<=2&&!strict_slot(cell))||(!cell.computed&&(cell.materialized_from<2||cell.materialized_from>=q||
                 !s.slots[p][cell.materialized_from-1].computed)))
                return {BarrierAction::Blocked,p,mixed};
            mixed+=!strict_slot(cell);
        }
        return {BarrierAction::Pass,c.end,mixed};
    }
    if(c.mode!=ReadMode::STRICT_RECOVERY&&!c.low_risk_calibrated)
        return {wait>=hard?BarrierAction::StrictTimeout:BarrierAction::Blocked,0,0};
    unsigned first=c.end,debt=0;bool ok=c.hidden_reference||c.mode!=ReadMode::STRICT_RECOVERY;
    const unsigned window=c.slack,old_end=c.end>window?c.end-window:0;
    for(unsigned p=0;p<c.end;++p)for(unsigned q=1;q<=c.round;++q) {
        const auto & slot=s.slots[p][q-1];
        bool valid=slot.valid&&slot.epoch==c.prefix_epoch&&(c.allow_cross_backend||slot.numeric==NumericClass::REFERENCE);
        if(c.mode==ReadMode::STRICT_RECOVERY)valid=valid&&(strict_slot(slot)||
            (policy_.allow_calibrated_gpu_strict&&c.low_risk_calibrated&&c.allow_cross_backend&&closed_slot(slot)));
        else if(c.mode==ReadMode::BOUNDED_APPROX) {
            if(!strict_slot(slot)) {
                ++debt;
                valid=valid&&p>=old_end&&slot.oldest_approx>=old_end&&slot.max_round_gap<=c.max_round_gap;
            }
        }
        if(!valid){ok=false;first=std::min(first,p);}
    }
    if(c.mode==ReadMode::BOUNDED_APPROX&&debt>c.max_debt)ok=false;
    if(ok)return {BarrierAction::Pass,c.end,debt};
    if(wait>=hard)return {BarrierAction::StrictTimeout,first,debt};
    if((c.mode==ReadMode::STRICT_RECOVERY&&wait>=policy_.strict_escalation_ms)||(c.mode==ReadMode::BOUNDED_APPROX&&wait>=policy_.bounded_escalation_ms))return {BarrierAction::HtpCatchUp,first,debt};
    return {BarrierAction::Blocked,first,debt};
}
} // namespace heteroloop
