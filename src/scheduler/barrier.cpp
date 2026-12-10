#include "scheduler/barrier.h"
#include <algorithm>

namespace heteroloop {
BarrierDecision DemandDrivenCausalBarrier::Check(const Snapshot & s,const ReadContract & c,double wait,double hard) const {
    if(!c.round||c.round>4||c.end>s.length||s.prefix_epoch!=c.prefix_epoch||s.commit_seq<c.min_commit_seq)return {BarrierAction::Conflict,0,0};
    if(c.mode!=ReadMode::STRICT_RECOVERY&&!c.low_risk_calibrated)return {BarrierAction::Blocked,0,0};
    unsigned first=c.end,debt=0;bool ok=c.hidden_reference||c.mode!=ReadMode::STRICT_RECOVERY;
    const unsigned window=std::min(c.slack,4u),old_end=c.end>window?c.end-window:0;
    for(unsigned p=0;p<c.end;++p)for(unsigned q=1;q<=c.round;++q) {
        const auto & slot=s.slots[p][q-1];
        bool valid=slot.valid&&slot.epoch==c.prefix_epoch;
        if(c.mode==ReadMode::STRICT_RECOVERY)valid=valid&&strict_slot(slot);
        else if(c.mode==ReadMode::BOUNDED_APPROX) {
            valid=valid&&(c.allow_cross_backend||slot.numeric==NumericClass::HTP_REFERENCE);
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
    if((c.mode==ReadMode::STRICT_RECOVERY&&wait>=120)||(c.mode==ReadMode::BOUNDED_APPROX&&wait>=40))return {BarrierAction::HtpCatchUp,first,debt};
    return {BarrierAction::Blocked,first,debt};
}
} // namespace heteroloop
