#include "scheduler/coordinator.h"
#include "runtime/transport.h"
#include <algorithm>
#include <cmath>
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
    Admission best;
    auto hold=[&](const char * reason){best.reason=reason;return best;};
    if(flags_.profile_only)return hold("profile_only");
    if(c.qos==QoS::URGENT)return hold("resource_stop");
    const bool blocking=c.need==RecoveryNeed::BlockedRead;
    if(c.qos==QoS::RED&&!blocking)return hold("red_optional");
    if(flags_.demand_admission&&!blocking&&!c.deep_demand&&!c.strict){
        best.action=Affinity::DROP_TO_REUSE;best.reason="no_demand";return best;
    }
    const auto & layout=profile_.layout();
    if(c.selected_cuda&&(!c.joint_cuda||c.strict||c.joint_projection!=JointProjection::Native))
        return hold("invalid_selected_recovery");
    if(c.joint_cuda&&((!c.strict&&!c.selected_cuda)||c.secondary_available||blocking||layout.segmented()||
       !flags_.hetero_repair||j.current_depth!=2||(j.target_depth!=4&&
       !(j.target_depth==3&&c.selected_cuda))||!c.resumable_tokens))
        return hold("invalid_joint_recovery");
    if(j.begin>=j.end||j.end>kContextLimit||j.current_depth>=j.target_depth||j.target_depth>layout.loops||
       !c.words_per_layer||c.words_per_layer>4096||!std::isfinite(c.remaining_window_ms)||c.remaining_window_ms<0)
        return hold("invalid_geometry_or_window");
    const unsigned query_len=std::min(kContextLimit,std::max({c.context_length,j.end,1u}));
    // A same-implementation secondary lane (CUDA/CUDA) can produce canonical
    // reference KV. Adreno/Hexagon still needs its separate calibrated contract.
    const bool gpu_strict=c.strict&&(secondary_reference_||(!layout.segmented()&&c.calibrated_strict&&policy_.allow_calibrated_gpu_strict));
    const bool native_only=(c.strict&&!gpu_strict)||!flags_.hetero_repair||c.qos==QoS::RED||
        (blocking&&!c.secondary_available);
    const bool yellow=flags_.resource_admission&&c.qos==QoS::YELLOW;
    const uint64_t layer_bytes=uint64_t(c.words_per_layer)*sizeof(uint16_t);
    const uint64_t slice_bytes=layer_bytes*layout.core;
    const double inflation=std::isfinite(c.rho_htp)?std::max(1.0,c.rho_htp):1.0;
    bool found=false,best_late=false;
    const std::string b8_key=std::string("gpu_B8_per_token_L")+(query_len<=512?"512":"2048");
    const bool has_b8_profile=profile_.GetProfile(b8_key).has_value();
    const unsigned max_batch=c.joint_cuda?JointLimit(c.joint_projection,policy_.max_gpu_batch):8u;
    for(unsigned b=1;b<=max_batch;++b) {
        if(c.joint_cuda){
            if(b>*c.resumable_tokens)continue;
        }else if(b!=1&&b!=2&&b!=4&&b!=8)continue;
        if(b>j.end-j.begin||((native_only||layout.segmented())&&b!=1))continue;
        if(c.qos==QoS::YELLOW&&!PolicyGuard::AllowBatch(b,c.qos,false,false,c.probe_known))continue;
        const bool resume=j.current_depth&&(!c.resumable_tokens||b<=*c.resumable_tokens);
        const unsigned rounds=j.target_depth-(resume?j.current_depth:0);
        // Mirror KvManager::PrepareLocked's read set, including resume stamps.
        const auto fixed=resume?0:layout.prelude;
        const auto read_bytes=layout.segmented()?uint64_t(j.begin)*layer_bytes*(fixed+(layout.last()?1:rounds)*layout.core):
            (uint64_t(c.selected_cuda?query_len:j.begin)*j.target_depth+(resume?b:0))*slice_bytes;
        const auto snapshot=layout.segmented()?read_bytes+2*layout.checkpoint_words()*sizeof(float):c.capture_snapshot?read_bytes:0;
        const auto staged=b*(rounds*slice_bytes+fixed*layer_bytes);
        const auto traffic=read_bytes+staged;
        const double prelude=resume?0:profile_.FixedBlock(query_len,false);
        const double htp=(profile_.HtpRound(query_len)*b*rounds+prelude)*inflation;
        for(auto a:{Affinity::GPU_BACKFILL,Affinity::HTP_REPAIR}) {
            if(!native_only&&((a==Affinity::GPU_BACKFILL&&policy_.affinity_mode=="htp_only")||
                (a==Affinity::HTP_REPAIR&&policy_.affinity_mode=="gpu_only")))continue;
            if(a==Affinity::GPU_BACKFILL) {
                if(native_only||!c.secondary_available)continue;
                // Legacy callers explicitly admitting B8 keep their contract.
                const unsigned cap=legacy_batch_override_&&c.allow_b8&&policy_.max_gpu_batch==4?8:policy_.max_gpu_batch;
                if(b>cap||!PolicyGuard::AllowBatch(b,c.qos,c.idle,c.allow_b8||policy_.allow_b8,c.probe_known))continue;
                if(b==8&&!has_b8_profile)continue;
            } else if(b>4&&!c.joint_cuda) {
                continue;
            }
            const double cost=a==Affinity::GPU_BACKFILL?(profile_.GpuBatch(query_len,b)*rounds+profile_.staging_ms()+prelude):htp;
            if(!blocking&&c.allowance&&(!c.allowance->Fits(b*rounds,cost)||
               (c.need==RecoveryNeed::ToolDeadline&&cost>c.remaining_window_ms))){
                ++best.budget_rejections;continue;
            }
            if(snapshot+staged>c.headroom_bytes){++best.memory_rejections;continue;}
            if(yellow&&!blocking){
                if(policy_.yellow_max_batch_ms&&cost>policy_.yellow_max_batch_ms){++best.occupancy_rejections;continue;}
                if(policy_.yellow_max_kv_mib&&traffic>policy_.yellow_max_kv_mib*MiB){++best.traffic_rejections;continue;}
            }
            const bool late=c.need==RecoveryNeed::ToolDeadline&&cost>c.remaining_window_ms;
            if(late&&b>1){++best.deadline_rejections;continue;}
            const double exposed=std::max(0.0,cost-c.remaining_window_ms);
            const double fg=yellow?(a==Affinity::GPU_BACKFILL?b*policy_.yellow_gpu_penalty:b*policy_.yellow_htp_penalty):0;
            const double busy=a==Affinity::HTP_REPAIR&&c.htp_busy?cost:0;
            const double u=j.expected_gain*b-exposed*policy_.utility_stall_weight-cost/(b*policy_.utility_cost_scale)-fg-busy;
            // One joint launch is available. Prefer the widest feasible
            // causal prefix after checking each candidate's actual cost.
            if(!found||(best_late&&!late)||(best_late==late&&(c.joint_cuda?b>best.batch:u>best.utility))){
                best.action=a;best.batch=b;best.utility=u;best.predicted_ms=cost;
                best.kv_bytes=traffic;best.snapshot_bytes=snapshot;best.staging_bytes=staged;
                best.reason=late?"single_after_window":native_only?"required_primary":"feasible";
                found=true;best_late=late;
            }
        }
    }
    if(!found)return hold(best.budget_rejections?"consumer_budget":best.memory_rejections?"memory_budget":best.occupancy_rejections?"occupancy_budget":
        best.traffic_rejections?"kv_budget":!c.secondary_available?"secondary_unavailable":"no_candidate");
    return best;
}
bool Coordinator::EpochDue(double t,bool event){if(t<last_epoch_)throw std::invalid_argument("epoch clock");if(event||t-last_epoch_>=policy_.epoch_ms){last_epoch_=t;return true;}return false;}
} // namespace heteroloop
