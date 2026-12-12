#include "runtime/token_exit.h"
#include <cmath>
#include <set>

namespace heteroloop {
void TokenExitPolicy::Validate() const {
    if(min_depth<1||min_depth>4||(signals!="gate_and_logits"&&signals!="logits"&&signals!="latent")||
       (signals=="latent"&&(!max_hidden_delta||*max_hidden_delta>2||max_far_attention))||
       (joint_scheduling&&(!enabled||!chunk_router))||(!joint_scheduling&&predicted_tool_window_ms!=0)||
       !std::isfinite(predicted_tool_window_ms)||predicted_tool_window_ms<0||predicted_tool_window_ms>1000000||
       !tool_call_kv_depth||tool_call_kv_depth>kRounds||!final_response_kv_depth||final_response_kv_depth>kRounds||
       (history_repair!="incremental"&&history_repair!="continue_full"&&history_repair!="restart_full")||
       !std::isfinite(max_entropy)||max_entropy<0||!std::isfinite(min_margin)||min_margin<0||
       !std::isfinite(min_exit_prob)||min_exit_prob<0||min_exit_prob>1||
       (max_hidden_delta&&(!std::isfinite(*max_hidden_delta)||*max_hidden_delta<0))||
       (max_far_attention&&(!std::isfinite(*max_far_attention)||*max_far_attention<0||*max_far_attention>1)))
        throw std::invalid_argument("invalid token exit thresholds");
}
Json TokenExitPolicy::ToJson() const {
    return Json::Object{{"schema_version",1},{"enabled",enabled},{"min_depth",int(min_depth)},
        {"signals",signals},{"max_entropy",max_entropy},{"min_margin",min_margin},{"min_exit_prob",min_exit_prob},
        {"max_hidden_delta",max_hidden_delta?Json(*max_hidden_delta):Json()},
        {"max_far_attention",max_far_attention?Json(*max_far_attention):Json()},
        {"history_repair",history_repair},{"chunk_router",chunk_router},
        {"joint_scheduling",joint_scheduling},{"predicted_tool_window_ms",predicted_tool_window_ms},
        {"tool_call_kv_depth",int(tool_call_kv_depth)},{"final_response_kv_depth",int(final_response_kv_depth)},
        {"quality_calibrated",false}};
}
TokenExitPolicy TokenExitPolicy::Load(const std::string & path) {
    const auto j=Json::ReadFile(path);TokenExitPolicy p;p.enabled=true;
    const std::set<std::string> fields={"schema_version","min_depth","signals","max_entropy","min_margin","min_exit_prob",
        "max_hidden_delta","max_far_attention","history_repair","chunk_router","tool_call_kv_depth","final_response_kv_depth",
        "joint_scheduling","predicted_tool_window_ms"};
    for(const auto & e:j.object())if(!fields.count(e.first))throw std::invalid_argument("unknown token exit field: "+e.first);
    if(j.at("schema_version").number()!=1)throw std::invalid_argument("token exit schema");
    for(const auto & e:j.object()){
        if(e.first=="min_depth"||e.first=="tool_call_kv_depth"||e.first=="final_response_kv_depth"){
            const auto v=e.second.number();
            if(v!=std::floor(v)||v<1||v>kRounds)throw std::invalid_argument("invalid depth: "+e.first);
            if(e.first=="min_depth")p.min_depth=unsigned(v);
            else if(e.first=="tool_call_kv_depth")p.tool_call_kv_depth=unsigned(v);
            else p.final_response_kv_depth=unsigned(v);
        }
        else if(e.first=="chunk_router")p.chunk_router=e.second.boolean();
        else if(e.first=="joint_scheduling")p.joint_scheduling=e.second.boolean();
        else if(e.first=="predicted_tool_window_ms")p.predicted_tool_window_ms=e.second.number();
        else if(e.first=="signals")p.signals=e.second.string();
        else if(e.first=="history_repair")p.history_repair=e.second.string();
        else if(e.first=="max_entropy")p.max_entropy=e.second.number();
        else if(e.first=="min_margin")p.min_margin=e.second.number();
        else if(e.first=="min_exit_prob")p.min_exit_prob=e.second.number();
        else if(e.first=="max_hidden_delta"&&!e.second.is_null())p.max_hidden_delta=e.second.number();
        else if(e.first=="max_far_attention"&&!e.second.is_null())p.max_far_attention=e.second.number();
    }
    p.Validate();return p;
}
TokenExitDecision EvaluateTokenExit(const TokenExitPolicy & p,const Features & f,unsigned position,unsigned depth) {
    if(p.enabled&&depth==kRounds){p.Validate();return {true,"max_depth"};}
    return CheckTokenConfidence(p,f,position,depth);
}
TokenExitDecision CheckTokenConfidence(const TokenExitPolicy & p,const Features & f,unsigned position,unsigned depth) {
    p.Validate();
    if(!p.enabled)return {false,"disabled"};
    if(depth<p.min_depth)return {false,"minimum_depth"};
    if(!f.current_round_observed||f.observed_position!=position||f.computed_depth!=depth)return {false,"wrong_feature_origin"};
    if(f.protected_slot)return {false,"protected_slot"};
    if(p.signals=="latent"){
        if(!std::isfinite(f.hidden_delta)||f.hidden_delta<0)return {false,"latent_missing"};
        if(f.hidden_delta>*p.max_hidden_delta)return {false,"latent_changing"};
        return {true,"latent_stable"};
    }
    if(!std::isfinite(f.logits_entropy)||!std::isfinite(f.top1_top2_margin))return {false,"missing_logits_features"};
    if(f.logits_entropy<0||f.top1_top2_margin<0)return {false,"invalid_logits_features"};
    if(f.logits_entropy>p.max_entropy)return {false,"entropy_high"};
    if(f.top1_top2_margin<p.min_margin)return {false,"margin_low"};
    if(p.signals=="gate_and_logits"){
        if(!std::isfinite(f.exit_gate_prob))return {false,"missing_gate"};
        if(f.exit_gate_prob<0||f.exit_gate_prob>1)return {false,"invalid_gate"};
        if(f.exit_gate_prob<p.min_exit_prob)return {false,"gate_low"};
    }
    if(p.max_hidden_delta&&(!std::isfinite(f.hidden_delta)||f.hidden_delta<0||f.hidden_delta>*p.max_hidden_delta))return {false,"hidden_unstable_or_missing"};
    if(p.max_far_attention&&(!std::isfinite(f.far_attention_mass)||f.far_attention_mass<0||f.far_attention_mass>*p.max_far_attention))return {false,"far_attention_high_or_missing"};
    return {true,"confidence_thresholds"};
}
}
