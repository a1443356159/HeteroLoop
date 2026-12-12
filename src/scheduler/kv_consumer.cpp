#include "scheduler/kv_consumer.h"
#include <algorithm>
#include <cmath>

namespace heteroloop {
void KvRecoveryBudget::Reserve(unsigned n,double ms){
    if(!n||!std::isfinite(ms)||ms<0||!Fits(n,ms))throw std::logic_error("invalid optional KV reservation");
    rounds-=n;service_ms-=ms;
}
void KvRecoveryBudget::Settle(double predicted,double actual){
    // Never refund cancelled graphs. An underestimated graph consumes the
    // excess before the next launch. A running graph is not preemptible.
    if(!std::isfinite(actual)||actual<0){service_ms=0;return;}
    service_ms=std::max(0.0,service_ms-std::max(0.0,actual-predicted));
}
void KvConsumerPolicy::Validate() const {
    if(!recent||recent>kContextLimit||!max_target_depth||max_target_depth>kRounds||budget.rounds>kContextLimit*kRounds||
       !std::isfinite(budget.service_ms)||budget.service_ms<0||budget.service_ms>1000000||
       !std::isfinite(max_wait_ms)||max_wait_ms<0||max_wait_ms>1000000)
        throw std::invalid_argument("invalid KV consumer limits");
    if(dependencies.mode!=KvDependencyMode::Full&&dependencies.mode!=KvDependencyMode::Selected&&
       dependencies.mode!=KvDependencyMode::Window)throw std::invalid_argument("invalid KV dependency");
    for(auto n:dependencies.lookback)if(n>kContextLimit||(n&&dependencies.mode!=KvDependencyMode::Window))
        throw std::invalid_argument("lookback requires window mode");
}
Json KvConsumerPolicy::ToJson() const {
    Json::Array lookback;
    for(auto n:dependencies.lookback)lookback.emplace_back(int(n));
    return Json::Object{{"schema_version",1},{"dependency",dependencies.name()},{"lookback",std::move(lookback)},
        {"recent",int(recent)},{"max_target_depth",int(max_target_depth)},
        {"tool_wait_only",tool_wait_only},{"max_optional_rounds",int(budget.rounds)},
        {"max_optional_ms",budget.service_ms},{"max_wait_ms",max_wait_ms}};
}
KvConsumerPolicy KvConsumerPolicy::Parse(const Json & j){
    KvConsumerPolicy p;
    if(j.object().size()!=p.ToJson().object().size()||j.at("schema_version").number()!=1)
        throw std::invalid_argument("invalid KV consumer schema");
    const auto integer=[](const Json & x){
        const double v=x.number();
        if(!std::isfinite(v)||v<0||v>kContextLimit*kRounds||v!=std::floor(v))
            throw std::invalid_argument("invalid KV consumer integer");
        return unsigned(v);
    };
    const auto & dep=j.at("dependency").string();
    const auto & w=j.at("lookback").array();
    if(w.size()!=kRounds)throw std::invalid_argument("expected one lookback per round");
    if(dep=="window")p.dependencies.mode=KvDependencyMode::Window;
    else if(dep=="selected")p.dependencies.mode=KvDependencyMode::Selected;
    else if(dep!="full")throw std::invalid_argument("invalid dependency policy");
    for(unsigned q=0;q<kRounds;++q)p.dependencies.lookback[q]=integer(w[q]);
    p.recent=integer(j.at("recent"));p.max_target_depth=integer(j.at("max_target_depth"));
    p.tool_wait_only=j.at("tool_wait_only").boolean();
    p.budget={integer(j.at("max_optional_rounds")),j.at("max_optional_ms").number()};
    p.max_wait_ms=j.at("max_wait_ms").number();
    p.Validate();return p;
}
std::vector<KvTarget> SelectKvTargets(const KvConsumerPolicy & policy,const KvConsumerSignals & s,const KvTargetSelector & select){
    if(!s.end||s.end>kContextLimit||!s.depth||s.depth>kRounds)throw std::invalid_argument("invalid KV consumer boundary");
    std::vector<KvTarget> targets;
    if(select){
        targets=select(s);
        if(targets.size()>kContextLimit)throw std::invalid_argument("oversized KV selection");
        for(const auto & t:targets)if(t.position>=s.end||!t.round||t.round>s.depth)
            throw std::invalid_argument("KV selection outside consumer");
    }else{
        for(unsigned p=s.end-std::min(s.end,policy.recent);p<s.end;++p)targets.push_back({p,s.depth});
    }
    return targets;
}
}
