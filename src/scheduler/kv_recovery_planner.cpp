#include "scheduler/kv_recovery_planner.h"
#include <algorithm>

namespace heteroloop {
KvRecoveryPlan KvRecoveryPlanner::Plan(const Snapshot & s,const std::vector<KvTarget> & targets,unsigned max_span_len,KvDependencies dep) {
    if(!max_span_len||s.length>s.slots.size())throw std::invalid_argument("KV recovery geometry");
    if(dep.truncated()&&(s.layout.segmented()||
       (dep.mode!=KvDependencyMode::Selected&&dep.mode!=KvDependencyMode::Window)))
        throw std::invalid_argument("truncated dependencies require per-loop Ouro KV");
    for(auto n:dep.lookback)if(n>kContextLimit||(n&&dep.mode!=KvDependencyMode::Window))
        throw std::invalid_argument("invalid dependency lookback");
    std::vector<unsigned> depth(s.length);
    for(const auto & t:targets){
        if(t.position>=s.length||!t.round||t.round>s.layout.loops)throw std::invalid_argument("KV recovery target");
        depth[t.position]=std::max(depth[t.position],t.round);
    }
    KvRecoveryPlan plan;
    // Only original targets extend windows. Recursive expansion of the newly
    // covered positions would turn any nonzero lookback into a full prefix.
    auto ready_depth=[&](unsigned p,unsigned limit){
        unsigned ready=0;
        while(ready<limit){
            const auto & cell=s.slots[p][ready];
            if(dep.truncated()?(!cell.valid||!cell.computed||cell.epoch!=s.prefix_epoch||
                                cell.numeric!=NumericClass::REFERENCE):p>=s.exact_prefix[ready])break;
            ++ready;
        }
        return ready;
    };
    std::array<unsigned,kRounds> left;
    left.fill(s.length);
    unsigned required=0;
    for(unsigned i=s.length;i>0;--i){
        const unsigned p=i-1;
        plan.requested_missing+=depth[p]-ready_depth(p,depth[p]);
        required=std::max(required,depth[p]);
        for(unsigned q=0;q<required;++q)plan.full_missing+=p>=s.exact_prefix[q];
        if(dep.truncated()){
            for(unsigned q=0;q<depth[p];++q)
                left[q]=std::min(left[q],p-std::min(p,dep.lookback[q]));
            // A deeper selected round implies its own lower rounds, even
            // when the user supplied a shorter window for those rounds.
            for(unsigned q=0;q<required;++q)if(left[q]<=p)depth[p]=q+1;
            continue;
        }
        depth[p]=required;
    }
    for(unsigned p=0;p<s.length;++p){
        const unsigned ready=ready_depth(p,depth[p]);
        if(ready==depth[p])continue;
        plan.closure_missing+=depth[p]-ready;
        if(!plan.spans.empty()){
            auto & last=plan.spans.back();
            if(last.end==p&&last.ready_depth==ready&&last.target_depth==depth[p]&&last.end-last.begin<max_span_len){
                ++last.end;
                continue;
            }
        }
        plan.spans.push_back({p,p+1,ready,depth[p]});
    }
    return plan;
}
}
