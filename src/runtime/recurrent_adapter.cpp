#include "runtime/recurrent_adapter.h"
#include <algorithm>
#include <cmath>

namespace heteroloop {
double RecurrentModelAdapter::LatentDistance(const std::vector<float> & a,const std::vector<float> & b){
    const auto missing=std::numeric_limits<double>::quiet_NaN();
    if(a.empty()||a.size()!=b.size())return missing;
    double aa=0,bb=0,ab=0;
    for(size_t i=0;i<a.size();++i){
        aa+=double(a[i])*a[i];bb+=double(b[i])*b[i];ab+=double(a[i])*b[i];
    }
    if(!std::isfinite(aa+bb+ab)||aa<=0||bb<=0)return missing;
    return std::sqrt(std::clamp(2-2*ab/std::sqrt(aa*bb),0.,4.));
}
StagedResult RecurrentModelAdapter::Execute(const GraphRequest & r){
    StagedResult out;out.request=r;out.reference_domain=reference_domain();
    out.numeric=produces_reference()?NumericClass::REFERENCE:NumericClass::CROSS_BACKEND_FP16;
    out.status=BackendStatus::UNAVAILABLE;
    if(!r.modules||!(r.snapshot.layout==layout_)||r.end!=r.begin+1||!r.r_end||r.r_begin>r.r_end||
       r.r_end>layout_.loops||r.modules->prefix.size()!=r.begin)return out;
    const auto & m=*r.modules;
    auto valid=[&](const ModuleActivation & a,unsigned layers){
        return a.kv.size()==size_t(m.width)*layers&&a.hidden.size()==layout_.hidden&&
            std::all_of(a.hidden.begin(),a.hidden.end(),[](float x){return std::isfinite(x);});
    };
    std::vector<float> x,h;
    if(!r.r_begin){
        auto a=RunPrelude(r);if(!valid(a,layout_.prelude))return out;
        x=std::move(a.hidden);h=x;out.input_kv=std::move(a.kv);
    }else{
        if(r.hidden.size()!=layout_.checkpoint_words())return out;
        x.assign(r.hidden.begin(),r.hidden.begin()+layout_.hidden);
        h.assign(r.hidden.begin()+layout_.hidden,r.hidden.end());
        out.input_kv=m.input_kv;out.slices=m.unpublished;
    }
    auto & f=out.features;
    f.observed_position=r.begin;f.computed_depth=r.r_end;
    f.logits_entropy=f.top1_top2_margin=f.exit_gate_prob=f.far_attention_mass=std::numeric_limits<double>::quiet_NaN();
    for(unsigned q=r.r_begin+1;q<=r.r_end;++q){
        auto a=RunCore(r,q,x,h);if(!valid(a,layout_.core))return out;
        if(q==r.r_end&&m.task==ModuleTask::Decode){
            f.hidden_delta=LatentDistance(h,a.hidden);f.current_round_observed=true;
        }
        out.slices.push_back({r.begin,q,std::move(a.kv)});h=std::move(a.hidden);
    }
    out.hidden=x;out.hidden.insert(out.hidden.end(),h.begin(),h.end());
    const bool readout=m.task==ModuleTask::FullRepair||(m.task==ModuleTask::Decode&&
        (!m.guard.enabled||r.r_end==layout_.loops||CheckTokenConfidence(m.guard,f,r.begin,r.r_end).exit));
    if(readout){
        auto a=RunCoda(r,h);if(!valid(a,layout_.coda))return out;
        out.output_kv=std::move(a.kv);
        if(m.task==ModuleTask::Decode)out.logits=RunHead(a.hidden);
    }
    out.staging_visible=true;out.status=BackendStatus::OK;
    return out;
}
}
