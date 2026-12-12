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
    const bool selected=selected_history();
    if(lookahead&&((selected?(lookahead->projection!=JointProjection::Native||max_target_depth<3||
          !lookahead->stride||lookahead->stride>lookahead->window||!std::isfinite(lookahead->alpha)||
          lookahead->alpha<=0||lookahead->alpha>64):
          (dependencies.truncated()||max_target_depth!=kRounds||lookahead->stride!=1||lookahead->alpha!=0))||tool_wait_only||
       !lookahead->max_paired_rows||lookahead->max_paired_rows>JointLimit(lookahead->projection,4)||
       lookahead->window>(selected?kContextLimit:32u)||lookahead->min_observations<2||lookahead->min_observations>lookahead->window||
       !std::isfinite(lookahead->min_score)||lookahead->min_score<0||lookahead->min_score>1))
        throw std::invalid_argument("invalid lookahead: use full R4 or selected native R3/R4 with stride and alpha");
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
    Json::Object result{{"schema_version",1},{"dependency",dependencies.name()},{"lookback",std::move(lookback)},
        {"recent",int(recent)},{"max_target_depth",int(max_target_depth)},
        {"tool_wait_only",tool_wait_only},{"max_optional_rounds",int(budget.rounds)},
        {"max_optional_ms",budget.service_ms},{"max_wait_ms",max_wait_ms}};
    if(lookahead){
        Json::Object a{{"window",int(lookahead->window)},
        {"min_observations",int(lookahead->min_observations)},{"min_score",lookahead->min_score},
        {"max_paired_rows",int(lookahead->max_paired_rows)},{"projection",JointName(lookahead->projection)}};
        if(selected_history()){a["stride"]=int(lookahead->stride);a["alpha"]=lookahead->alpha;}
        result["lookahead"]=std::move(a);
    }
    return result;
}
KvConsumerPolicy KvConsumerPolicy::Parse(const Json & j){
    KvConsumerPolicy p;
    if(j.object().size()!=p.ToJson().object().size()+j.object().count("lookahead")||j.at("schema_version").number()!=1)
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
    if(j.object().count("lookahead")){
        const auto & a=j.at("lookahead");
        const bool selected=p.dependencies.mode==KvDependencyMode::Selected;
        if(a.object().size()!=3+a.object().count("max_paired_rows")+a.object().count("projection")+(selected?2:0))throw std::invalid_argument("invalid lookahead schema");
        p.lookahead=LookaheadPolicy{integer(a.at("window")),integer(a.at("min_observations")),a.at("min_score").number()};
        if(selected){
            p.lookahead->stride=integer(a.at("stride"));p.lookahead->alpha=a.at("alpha").number();
        }
        if(a.object().count("max_paired_rows"))p.lookahead->max_paired_rows=integer(a.at("max_paired_rows"));
        if(a.object().count("projection")){
            const auto & mode=a.at("projection").string();
            if(mode=="native")p.lookahead->projection=JointProjection::Native;
            else if(mode=="grouped")p.lookahead->projection=JointProjection::Grouped;
            else if(mode!="compact")throw std::invalid_argument("unknown joint projection");
        }
    }
    p.Validate();return p;
}
void KvLookahead::Observe(const LookaheadPolicy & policy,unsigned pos,uint64_t epoch,uint64_t version,
                          const std::vector<float> & q,const std::vector<float> & k){
    const auto valid=[](const auto & v){return v.size()==256&&std::all_of(v.begin(),v.end(),[](float f){return std::isfinite(f);});};
    if(!valid(q)||!valid(k)||!version||!policy.window){keys_.clear();query_.clear();observations_=0;return;}
    if(!keys_.empty()&&(keys_.back().epoch!=epoch||keys_.back().position>=pos)){keys_.clear();observations_=0;}
    while(keys_.size()>=policy.window)keys_.pop_front();
    ++observations_;
    keys_.push_back({pos,epoch,version,k});query_=q;
}
std::optional<LookaheadHit> KvLookahead::Predict(const LookaheadPolicy & policy,const Snapshot & s,
                                                std::optional<LookaheadHit> * below_threshold) const {
    if(below_threshold)below_threshold->reset();
    const auto ranked=Rank(policy,s);
    if(ranked.empty())return {};
    if(ranked.front().score<policy.min_score){
        if(below_threshold)*below_threshold=ranked.front();
        return {};
    }
    return ranked.front();
}
std::vector<LookaheadHit> KvLookahead::Rank(const LookaheadPolicy & policy,const Snapshot & s) const {
    if(!policy.stride||observations_%policy.stride)return {};
    if(keys_.empty()||keys_.back().position+1!=s.length||s.length>s.slots.size()||s.exact_prefix[3]>=s.length)return {};
    std::vector<const Entry *> rows;
    for(const auto & e:keys_){
        if(e.position>=s.length)continue;
        const auto & h=s.slots[e.position][1];
        if(e.epoch==s.prefix_epoch&&h.epoch==e.epoch&&h.version==e.version&&strict_slot(h))rows.push_back(&e);
    }
    if(rows.empty()||rows.back()!=&keys_.back()||rows.size()<policy.min_observations)return {};
    // Use the last committed Q as a proxy at the NEXT position. Q^T R(k-t) K
    // applies the relative NeoX rotation without fetching any historical KV.
    static const auto frequency=[]{
        std::array<double,64> f{};
        for(unsigned d=0;d<64;++d)f[d]=std::pow(1e6,-double(d)/64);
        return f;
    }();
    std::vector<double> scores(rows.size()),logits(rows.size());
    std::vector<bool> in_band(rows.size(),policy.alpha==0);
    for(unsigned offset:{0u,128u}){
        for(size_t i=0;i<rows.size();++i){
            const auto & k=rows[i]->key;
            double sum=0;
            for(unsigned d=0;d<64;++d){
                const auto a=offset+d,b=a+64;
                const double angle=(double(rows[i]->position)-s.length)*frequency[d];
                const double c=std::cos(angle),sine=std::sin(angle);
                sum+=query_[a]*(k[a]*c-k[b]*sine)+query_[b]*(k[a]*sine+k[b]*c);
            }
            logits[i]=sum/std::sqrt(128.);
        }
        const double top=*std::max_element(logits.begin(),logits.end());
        for(size_t i=0;i<rows.size();++i)if(logits[i]>=top-policy.alpha)in_band[i]=true;
        double z=0;
        for(auto & x:logits){x=std::exp(x-top);z+=x;}
        for(size_t i=0;i<rows.size();++i)scores[i]+=0.5*logits[i]/z;
    }
    std::vector<LookaheadHit> ranked;
    for(size_t i=0;i<rows.size();++i){
        const auto pos=rows[i]->position;
        if(!in_band[i]||pos<s.exact_prefix[3]||strict_slot(s.slots[pos][3]))continue;
        if(policy.alpha>0&&(scores[i]<policy.min_score||s.slots[pos][2].computed||s.slots[pos][3].computed))continue;
        ranked.push_back({pos,scores[i],unsigned(rows.size())});
    }
    std::stable_sort(ranked.begin(),ranked.end(),[](const auto & a,const auto & b){return a.score>b.score;});
    return ranked;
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
