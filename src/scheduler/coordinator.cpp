#include "scheduler/coordinator.h"
#include "runtime/transport.h"
#include <algorithm>
#include <limits>

namespace heteroloop {
FeatureFlags FeatureFlags::Ablation(unsigned b){
    if(b>5)throw std::invalid_argument("ablation must be B0..B5");
    FeatureFlags f;f.adaptive_depth=false; // shared frozen exit trace isolates the 2x2 scheduler matrix
    f.demand_admission=b==3||b==5;f.resource_admission=b==4||b==5;f.htp_full=b==0;f.hetero_repair=b>=2;return f;
}
ExitDecision Coordinator::PlanStep(const RouterInput & in,bool commit){
    if(in.qos==QoS::URGENT)return {4,4,false,false};
    if(flags_.htp_full||in.protect_output)return {4,4,false,in.stage!=AgentStage::TOOL_WAIT};
    if(policy_.fixed_output_depth)return {policy_.fixed_output_depth,4,false,in.stage!=AgentStage::TOOL_WAIT};
    if(!flags_.adaptive_depth)return {4,4,false,in.stage!=AgentStage::TOOL_WAIT};
    auto preview=router_;const auto result=preview.Decide(in);
    if(commit)router_=std::move(preview);
    return result;
}
Admission Coordinator::PlanRecovery(const RecoveryJob & j,const AdmissionContext & c) const {
    if(flags_.profile_only)return {};
    if(c.qos==QoS::URGENT)return {Affinity::DEFER_HOLD,1,0};
    const bool blocking=c.need==RecoveryNeed::BlockedRead;
    if(c.qos==QoS::RED)return blocking?Admission{Affinity::HTP_REPAIR,1,0}:Admission{};
    if(flags_.demand_admission&&!blocking&&!c.deep_demand&&!c.strict)return {Affinity::DROP_TO_REUSE,1,0};
    const unsigned query_len=std::min(kContextLimit,std::max({c.context_length,j.end,1u}));
    // A same-implementation secondary lane (CUDA/CUDA) can produce canonical
    // reference KV. Adreno/Hexagon still needs its separate calibrated contract.
    const bool gpu_strict=c.strict&&(secondary_reference_||(c.calibrated_strict&&policy_.allow_calibrated_gpu_strict));
    if((c.strict&&!gpu_strict)||!flags_.hetero_repair)return {Affinity::HTP_REPAIR,1,j.expected_gain-profile_.HtpRound(query_len)};
    Admission best;best.utility=-std::numeric_limits<double>::infinity();
    bool found=false;
    const std::string b8_key=std::string("gpu_B8_per_token_L")+(query_len<=512?"512":"2048");
    const bool has_b8_profile=profile_.GetProfile(b8_key).has_value();
    for(unsigned b:{1u,2u,4u,8u}) {
        if(b>j.end-j.begin)continue;
        const double rounds=c.resumable_tokens&&b>*c.resumable_tokens?j.target_depth:j.target_depth-j.current_depth;
        const double htp=profile_.HtpRound(query_len)*b*rounds;
        for(auto a:{Affinity::GPU_BACKFILL,Affinity::HTP_REPAIR}) {
            if((a==Affinity::GPU_BACKFILL&&policy_.affinity_mode=="htp_only")||(a==Affinity::HTP_REPAIR&&policy_.affinity_mode=="gpu_only"))continue;
            if(a==Affinity::GPU_BACKFILL) {
                // Legacy callers explicitly admitting B8 keep their contract.
                const unsigned cap=legacy_batch_override_&&c.allow_b8&&policy_.max_gpu_batch==4?8:policy_.max_gpu_batch;
                if(b>cap||!PolicyGuard::AllowBatch(b,c.qos,c.idle,c.allow_b8||policy_.allow_b8))continue;
                if(b==8&&!has_b8_profile)continue;
            } else if(b>4) {
                continue;
            }
            const double cost=a==Affinity::GPU_BACKFILL?(profile_.GpuBatch(query_len,b)*rounds+profile_.staging_ms()):htp;
            // A late return must still make progress. Limit non-preemptible
            // work to a single position if no larger batch fits the hint.
            if(c.need==RecoveryNeed::ToolDeadline&&b>1&&cost>c.remaining_window_ms)continue;
            const double exposed=std::max(0.0,cost-c.remaining_window_ms);
            const double fg=flags_.resource_admission&&c.qos==QoS::YELLOW?(a==Affinity::GPU_BACKFILL?b*policy_.yellow_gpu_penalty:b*policy_.yellow_htp_penalty):0;
            const double busy=a==Affinity::HTP_REPAIR&&c.htp_busy?cost:0;
            const double u=j.expected_gain*b-exposed*policy_.utility_stall_weight-cost/(b*policy_.utility_cost_scale)-fg-busy;
            if(!found||u>best.utility){best={a,b,u};found=true;}
        }
    }
    if(!found)return {Affinity::DEFER_HOLD,1,0};
    return best;
}
bool Coordinator::EpochDue(double t,bool event){if(t<last_epoch_)throw std::invalid_argument("epoch clock");if(event||t-last_epoch_>=policy_.epoch_ms){last_epoch_=t;return true;}return false;}
} // namespace heteroloop
