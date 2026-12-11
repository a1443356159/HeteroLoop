#include "runtime/policy.h"
#include <cmath>
#include <stdexcept>

namespace heteroloop {
namespace {
double number(const Json & j,double lo,double hi,bool integral) {
    const double v=j.number();
    if(!std::isfinite(v)||v<lo||v>hi||(integral&&std::floor(v)!=v))throw std::invalid_argument("policy value out of range");
    return v;
}
bool one_of(const std::string & s,std::initializer_list<const char *> values) {
    for(auto v:values)if(s==v)return true;
    return false;
}
}
void PolicyConfig::Set(const std::string & key,const Json & value) {
#define HL_BOOL(n,v) if(key==#n){n=value.boolean();return;}
#define HL_UINT(n,v,lo,hi) if(key==#n){n=unsigned(number(value,lo,hi,true));return;}
#define HL_SIZE(n,v,lo,hi) if(key==#n){n=size_t(number(value,lo,hi,true));return;}
#define HL_DOUBLE(n,v,lo,hi) if(key==#n){n=number(value,lo,hi,false);return;}
#define HL_STRING(n,v) if(key==#n){n=value.string();return;}
#include "runtime/policy_fields.inc"
#undef HL_BOOL
#undef HL_UINT
#undef HL_SIZE
#undef HL_DOUBLE
#undef HL_STRING
    throw std::invalid_argument("unknown policy parameter: "+key);
}
Json PolicyConfig::ToJson() const {
    Json::Object o;
#define HL_BOOL(n,v) o[#n]=n;
#define HL_UINT(n,v,lo,hi) o[#n]=double(n);
#define HL_SIZE(n,v,lo,hi) o[#n]=double(n);
#define HL_DOUBLE(n,v,lo,hi) o[#n]=n;
#define HL_STRING(n,v) o[#n]=n;
#include "runtime/policy_fields.inc"
#undef HL_BOOL
#undef HL_UINT
#undef HL_SIZE
#undef HL_DOUBLE
#undef HL_STRING
    return o;
}
void PolicyConfig::Validate() const {
    // Also validate programmatically constructed configurations.
    PolicyConfig checked;const auto json=ToJson();for(const auto & e:json.object())checked.Set(e.first,e.second);
    if(!one_of(timing_policy,{"immediate","on_demand","periodic","fixed_lag","demand_aware"})||
       !one_of(barrier_mode_override,{"auto","strict","bounded","best_available","fixed_lag"})||
       !one_of(affinity_mode,{"bidirectional","gpu_only","htp_only"})||
       !one_of(transport_policy,{"asymmetric","staging_only","dmabuf_only"}))throw std::invalid_argument("invalid policy enum");
    if(mem_floor_mib<1536||mem_reopen_mib<2048||thermal_urgent_level>4)
        throw std::invalid_argument("safety bounds: mem_floor >=1536 MiB, mem_reopen >=2048 MiB, thermal_urgent <=4");
    if((max_gpu_batch!=1&&max_gpu_batch!=2&&max_gpu_batch!=4&&max_gpu_batch!=8)||
       mem_reopen_mib<mem_floor_mib||rho_htp_yellow>rho_htp_red||rho_htp_reopen>rho_htp_yellow||
       thermal_yellow_level>thermal_urgent_level||
       (thermal_red_limit&&(thermal_red_limit<thermal_yellow_level||thermal_red_limit>thermal_urgent_level)))throw std::invalid_argument("inconsistent policy thresholds");
}
void PolicyConfig::Apply(const Json & json) {
    auto updated=*this;
    for(const auto & e:json.object())updated.Set(e.first,e.second);
    updated.Validate();*this=updated;
}
PolicyConfig PolicyConfig::Load(const std::string & path){PolicyConfig p;p.Apply(Json::ReadFile(path));return p;}
FeatureFlags PolicyConfig::Flags() const{return {adaptive_depth,demand_admission,resource_admission,hetero_repair,htp_full,profile_only};}
void PolicyConfig::SetFlags(const FeatureFlags & f){adaptive_depth=f.adaptive_depth;demand_admission=f.demand_admission;resource_admission=f.resource_admission;hetero_repair=f.hetero_repair;htp_full=f.htp_full;profile_only=f.profile_only;}
PolicyConfig PolicyConfig::Ablation(unsigned b){PolicyConfig p;p.SetFlags(FeatureFlags::Ablation(b));return p;}
bool PolicyConfig::TimingReady(unsigned pos,unsigned len,bool tool_wait,bool deep_read,bool predicted) const {
    if(deep_read)return true;
    if(timing_policy=="on_demand")return false;
    if(timing_policy=="immediate")return true;
    if(timing_policy=="periodic"||timing_policy=="fixed_lag")return len>=pos&&len-pos>=periodic_lag;
    return !demand_admission||predicted||tool_wait;
}
} // namespace heteroloop
