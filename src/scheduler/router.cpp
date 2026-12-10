#include "scheduler/router.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace heteroloop {
double DebtAwareChunkRouter::Cost(unsigned d,const RouterInput & in) const {
    if(!d||d>4)throw std::invalid_argument("router depth");
    const double eta=in.qos>=QoS::RED?0:std::clamp(in.overlap,0.0,1.0);
    return in.decode_ms[d-1]+in.risk_lambda*in.exit_risk[d-1]+(d<4?std::clamp(in.future_demand_probability,0.0,1.0)*(1-eta)*in.repair_round_ms*(4-d)*(1+in.pending_debt/16):0);
}
ExitDecision DebtAwareChunkRouter::Decide(const RouterInput & in) {
    if(started_&&in.position<=last_position_)throw std::invalid_argument("router positions must advance");
    const auto & f=in.features;
    if(f.observed_position>in.position)throw std::invalid_argument("future feature rejected");
    const bool stage_change=!started_||in.stage!=stage_;
    if(stage_change){depth_=4;calm_=0;risky_=0;lock_until_=in.position;}
    started_=true;stage_=in.stage;last_position_=in.position;
    if(in.stage==AgentStage::TOOL_WAIT)return {4,4,false,false};
    const bool uncertain=!f.valid||!f.computed_depth||f.computed_depth>4||in.position-f.observed_position>16||
        !std::isfinite(f.logits_entropy)||!std::isfinite(f.top1_top2_margin)||!std::isfinite(f.exit_gate_prob)||!std::isfinite(f.far_attention_mass)||
        f.top1_top2_margin<0.15||f.logits_entropy>3.0||f.exit_gate_prob<0.8||f.far_attention_mass>0.6;
    const bool protected_stage=in.stage==AgentStage::PLANNING||in.stage==AgentStage::RESULT_REASONING||f.protected_slot||!f.calibrated_low_risk;
    if(uncertain||protected_stage) {
        calm_=0;++risky_;depth_=4;
        // Immediate two-token lock; consecutive danger locks the rest of the chunk as well.
        lock_until_=std::max(lock_until_,in.position+2);
        if(risky_>=2)lock_until_=std::max(lock_until_,((in.position/16)+1)*16);
        return {4,4,true,true};
    }
    ++calm_;risky_=0;
    if(in.position>=lock_until_&&(in.position%16==0||stage_change)&&calm_>=8) {
        const unsigned minimum=(in.stage==AgentStage::TOOL_CALL&&in.allow_r1_exit)?1u:2u;
        unsigned selected=4;double best=std::numeric_limits<double>::infinity();
        for(unsigned d=minimum;d<=4;++d){const auto cost=Cost(d,in);if(cost<best){best=cost;selected=d;}}
        depth_=selected;
    }
    const unsigned target_kv=(in.stage==AgentStage::FINAL_RESPONSE&&in.future_demand_probability<=0.0)?depth_:std::max(depth_,4u);
    return {depth_,target_kv,in.position<lock_until_,true};
}
} // namespace heteroloop
