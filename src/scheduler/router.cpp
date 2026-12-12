#include "scheduler/router.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace heteroloop {
bool GuardAllowsShallow(const Features & f,unsigned position,const PolicyConfig & p) {
    if(!p.token_safety_guard)return true;
    return f.valid&&f.computed_depth&&f.computed_depth<=4&&f.observed_position<=position&&
        position-f.observed_position<=p.feature_max_age&&std::isfinite(f.logits_entropy)&&
        std::isfinite(f.top1_top2_margin)&&std::isfinite(f.exit_gate_prob)&&std::isfinite(f.far_attention_mass)&&
        f.logits_entropy>=0&&f.top1_top2_margin>=0&&f.exit_gate_prob>=0&&f.exit_gate_prob<=1&&
        f.far_attention_mass>=0&&f.far_attention_mass<=1&&
        f.top1_top2_margin>=p.guard_min_margin&&f.logits_entropy<=p.guard_max_entropy&&
        f.exit_gate_prob>=p.guard_min_exit_prob&&f.far_attention_mass<=p.guard_max_far_attn&&!f.protected_slot;
}
double DebtAwareChunkRouter::Cost(unsigned d,const RouterInput & in) const {
    if(!d||d>4)throw std::invalid_argument("router depth");
    const double eta=in.qos>=QoS::RED?0:std::clamp(in.overlap,0.0,1.0);
    const double lambda=in.risk_lambda==10?policy_.risk_lambda:in.risk_lambda; // legacy per-step override
    return in.decode_ms[d-1]+lambda*in.exit_risk[d-1]+(d<4&&policy_.debt_aware_router?std::clamp(in.future_demand_probability,0.0,1.0)*(1-eta)*in.repair_round_ms*(4-d)*(1+in.pending_debt/policy_.router_debt_scale):0);
}
ExitDecision DebtAwareChunkRouter::Decide(const RouterInput & in) {
    if(started_&&in.position<=last_position_)throw std::invalid_argument("router positions must advance");
    const auto & f=in.features;
    if(f.observed_position>in.position)throw std::invalid_argument("future feature rejected");
    const bool stage_change=!started_||in.stage!=stage_;
    if(stage_change){depth_=4;calm_=0;risky_=0;lock_until_=in.position;}
    started_=true;stage_=in.stage;last_position_=in.position;
    if(in.stage==AgentStage::TOOL_WAIT)return {4,4,false,false};
    if(!policy_.adaptive_depth||policy_.htp_full)return {4,4,false,true};
    const bool uncertain=!GuardAllowsShallow(f,in.position,policy_);
    const bool protected_stage=policy_.stage_prior_enabled&&(in.stage==AgentStage::PLANNING||in.stage==AgentStage::RESULT_REASONING||!f.calibrated_low_risk);
    if(uncertain||protected_stage) {
        calm_=0;++risky_;depth_=4;
        // Immediate two-token lock; consecutive danger locks the rest of the chunk as well.
        lock_until_=std::max(lock_until_,in.position+policy_.hysteresis_danger_lock);
        if(policy_.hysteresis_danger_lock&&risky_>=policy_.hysteresis_danger_lock)lock_until_=std::max(lock_until_,((in.position/policy_.chunk_size)+1)*policy_.chunk_size);
        return {4,4,true,true};
    }
    ++calm_;risky_=0;
    if(in.position>=lock_until_&&(in.position%policy_.chunk_size==0||stage_change)&&calm_>=policy_.hysteresis_calm_window) {
        const unsigned minimum=((in.stage==AgentStage::TOOL_CALL||!policy_.stage_prior_enabled)&&(policy_.allow_r1_exit||in.allow_r1_exit))?1u:2u;
        unsigned selected=4;double best=std::numeric_limits<double>::infinity();
        for(unsigned d=minimum;d<=4;++d){const auto cost=Cost(d,in);if(cost<best){best=cost;selected=d;}}
        depth_=selected;
    }
    const unsigned target_kv=(policy_.timing_policy=="demand_aware"&&in.stage==AgentStage::FINAL_RESPONSE&&in.future_demand_probability<=0.0)?depth_:std::max(depth_,4u);
    return {depth_,target_kv,in.position<lock_until_,true};
}
bool GuardedChunkRouter::AtBoundary(const RouterInput & in,const PolicyConfig & policy) const {
    return !started_||stage_!=in.stage||in.position-begin_>=policy.chunk_size;
}
unsigned GuardedChunkRouter::Plan(const RouterInput & in,unsigned minimum,const PolicyConfig & policy,const ChunkEstimate * joint,unsigned maximum){
    if(!minimum||minimum>maximum||maximum>kRounds)throw std::invalid_argument("guarded chunk limits");
    const bool reset=!started_||stage_!=in.stage;
    if(!reset&&next_!=in.position)throw std::logic_error("guarded chunk position changed");
    const bool boundary=AtBoundary(in,policy);
    if(reset){
        started_=true;stage_=in.stage;begin_=in.position;
        depth_=minimum;calm_=lock_=0;
    }
    if(boundary){
        begin_=in.position;
        forecast_.reset();
        if(!reset&&!lock_&&calm_>=policy.hysteresis_calm_window&&depth_>minimum){
            --depth_;
            calm_=0;
        }
        floor_=depth_;
        if(joint||in.has_cost_estimate){
            // The cost can only raise the floor. Current-token signals still gate exit.
            if(joint)forecast_=joint->forecast;
            DebtAwareChunkRouter costs(policy);
            double best=std::numeric_limits<double>::infinity();
            for(unsigned d=depth_;d<=maximum;++d){
                const auto value=joint?joint->costs[d-1].score_ms:costs.Cost(d,in);
                if(!std::isfinite(value)||value<0)throw std::invalid_argument("invalid guarded chunk cost");
                if(value<best){best=value;depth_=d;}
            }
        }
    }
    next_=in.position+1;
    return depth_;
}
void GuardedChunkRouter::Observe(unsigned actual,bool confident,const PolicyConfig & policy){
    if(!started_||actual<depth_||actual>kRounds)throw std::logic_error("invalid guarded depth");
    if(actual>depth_||!confident){
        depth_=actual;
        calm_=0;lock_=policy.hysteresis_danger_lock;
    }else{
        ++calm_;
        if(lock_)--lock_;
    }
}
} // namespace heteroloop
