#include "scheduler/kv_recovery_planner.h"
#include <algorithm>

namespace heteroloop {
KvRecoveryPlan KvRecoveryPlanner::Plan(const Snapshot & s,const std::vector<KvTarget> & targets,unsigned max_span_len) {
    if(!max_span_len||s.length>s.slots.size())throw std::invalid_argument("KV recovery geometry");
    std::vector<unsigned> depth(s.length);
    for(const auto & t:targets){
        if(t.position>=s.length||!t.round||t.round>s.layout.loops)throw std::invalid_argument("KV recovery target");
        depth[t.position]=std::max(depth[t.position],t.round);
    }
    KvRecoveryPlan plan;
    // A deeper read to the right constrains every earlier position. Charge
    // shared ancestors once, and do not depend on the order of target hints.
    unsigned required=0;
    for(unsigned i=s.length;i>0;--i){
        const unsigned p=i-1;
        if(depth[p])for(unsigned q=0;q<depth[p];++q)
            plan.requested_missing+=p>=s.exact_prefix[q];
        required=std::max(required,depth[p]);
        depth[p]=required;
    }
    for(unsigned p=0;p<s.length&&depth[p];++p){
        unsigned ready=0;
        while(ready<depth[p]&&p<s.exact_prefix[ready])++ready;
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
