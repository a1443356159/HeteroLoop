#include "runtime/profile.h"
#include <cmath>

namespace heteroloop {
Profile Profile::Load(const std::string & path) {
    Profile p;p.data_=Json::ReadFile(path);
    if(p.data_.at("schema_version").number()!=1 || p.data_.at("model").at("physical_layers").number()!=24 ||
       p.data_.at("model").at("loop_count").number()!=4 || p.data_.at("model").at("block_count").number()!=96)
        throw std::invalid_argument("profile identity");
    for(const auto & e:p.data_.at("measurements_ms").object())
        if(!std::isfinite(e.second.number()) || e.second.number()<=0)throw std::invalid_argument("invalid profile measurement");
    for(const auto * key:{"htp_round_L512","htp_round_L2048","gpu_B1_per_token_L512","gpu_B2_per_token_L512","gpu_B4_per_token_L512","gpu_B1_per_token_L2048","gpu_B2_per_token_L2048","gpu_B4_per_token_L2048","staging_small_mid"})
        if(!p.GetProfile(key))throw std::invalid_argument(std::string("missing profile ")+key);
    return p;
}
std::optional<double> Profile::GetProfile(const std::string & key) const {
    const auto & o=data_.at("measurements_ms").object();auto i=o.find(key);if(i==o.end())return {};return i->second.number();
}
double Profile::HtpRound(unsigned l) const {
    if(l>2048)throw std::invalid_argument("unprofiled context");
    return *GetProfile(l<=512?"htp_round_L512":"htp_round_L2048");
}
double Profile::GpuBatch(unsigned l,unsigned b) const {
    if(l>2048 || (b!=1&&b!=2&&b!=4&&b!=8))throw std::invalid_argument("unprofiled GPU graph");
    const auto key="gpu_B"+std::to_string(b)+"_per_token_L"+(l<=512?"512":"2048");
    auto v=GetProfile(key);if(!v)throw std::invalid_argument("missing profile "+key);return *v*b;
}
double Profile::staging_ms() const {return *GetProfile("staging_small_mid");}
} // namespace heteroloop
