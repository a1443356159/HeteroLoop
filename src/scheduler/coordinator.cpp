#include "scheduler/coordinator.h"
#include <algorithm>
#include <limits>

namespace heteroloop {
FeatureFlags FeatureFlags::Ablation(unsigned b){
    if(b>5)throw std::invalid_argument("ablation must be B0..B5");
    FeatureFlags f;f.adaptive_depth=false; // shared frozen exit trace isolates the 2x2 scheduler matrix
    f.demand_admission=b==3||b==5;f.resource_admission=b==4||b==5;f.htp_full=b==0;f.hetero_repair=b>=2;return f;
}
ExitDecision Coordinator::PlanStep(const RouterInput & in){
    if(flags_.htp_full||!flags_.adaptive_depth)return {4,4,false,in.stage!=AgentStage::TOOL_WAIT};
    return router_.Decide(in);
}
Admission Coordinator::PlanRecovery(const RecoveryJob & j,const AdmissionContext & c) const {
    if(flags_.profile_only)return {};
    if(flags_.demand_admission&&!c.deep_demand&&!c.strict)return {Affinity::DROP_TO_REUSE,1,0};
    if(c.qos==QoS::URGENT)return c.strict?Admission{Affinity::HTP_REPAIR,1,0}:Admission{Affinity::DROP_TO_REUSE,1,0};
    if(c.qos==QoS::RED)return c.strict||c.tool_wait?Admission{Affinity::HTP_REPAIR,1,0}:Admission{};
    // Strict always uses HTP_REFERENCE; GPU closure cannot upgrade its numeric provenance.
    if(c.strict||!flags_.hetero_repair)return {Affinity::HTP_REPAIR,1,j.expected_gain-profile_.HtpRound(512)};
    Admission best;best.utility=-std::numeric_limits<double>::infinity();
    for(unsigned b:{1u,2u,4u}) {
        if(b>j.end-j.begin||(c.qos==QoS::YELLOW&&b>2))continue;
        const double rounds=j.target_depth-j.current_depth;
        const double gpu=profile_.GpuBatch(512,b)*rounds+profile_.staging_ms();
        const double htp=profile_.HtpRound(512)*b*rounds;
        for(auto a:{Affinity::GPU_BACKFILL,Affinity::HTP_REPAIR}) {
            const double cost=a==Affinity::GPU_BACKFILL?gpu:htp;
            const double exposed=std::max(0.0,cost-c.remaining_window_ms);
            const double fg=flags_.resource_admission&&c.qos==QoS::YELLOW?(a==Affinity::GPU_BACKFILL?b*10.0:b*2.0):0;
            const double busy=a==Affinity::HTP_REPAIR&&c.htp_busy?cost:0;
            const double u=j.expected_gain*b-exposed*0.1-cost/(b*10)-fg-busy;
            if(u>best.utility)best={a,b,u};
        }
    }
    return best;
}
bool Coordinator::EpochDue(double t,bool event){if(t<last_epoch_)throw std::invalid_argument("epoch clock");if(event||t-last_epoch_>=20){last_epoch_=t;return true;}return false;}
} // namespace heteroloop
