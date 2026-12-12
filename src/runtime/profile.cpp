#include "runtime/profile.h"
#include <cmath>

namespace heteroloop {
Profile Profile::Load(const std::string & path) {
    return FromJson(Json::ReadFile(path));
}
Profile Profile::FromJson(Json data) {
    Profile p;p.data_=std::move(data);
    const auto & m=p.data_.at("model");
    if(m.object().count("architecture")&&m.at("architecture").string()!="ouro"){
        const auto loops=m.at("loop_count").number();
        const auto & cache=m.at("recurrent_kv_cache_mode").string();
        if(m.at("architecture").string()!="dory"||!std::isfinite(loops)||loops<1||loops>kRounds||loops!=std::floor(loops)||
           (cache!="per_loop"&&cache!="last_loop"))throw std::invalid_argument("unsupported segmented model");
        p.layout_=ModelLayout::Dory(unsigned(loops),cache=="per_loop"?CacheMode::PerLoop:CacheMode::LastLoop);
        if(m.at("hidden_dim").number()!=p.layout_.hidden)throw std::invalid_argument("Dory hidden width");
        for(const auto * key:{"prelude_L512","prelude_L2048","coda_L512","coda_L2048"})
            if(!p.GetProfile(key))throw std::invalid_argument(std::string("missing profile ")+key);
    }
    const auto & l=p.layout_;
    if(p.data_.at("schema_version").number()!=1 || m.at("physical_layers").number()!=l.prelude+l.core+l.coda ||
       m.at("loop_count").number()!=l.loops || m.at("block_count").number()!=l.prelude+l.core*l.loops+l.coda)
        throw std::invalid_argument("profile identity");
    for(const auto & e:p.data_.at("measurements_ms").object())
        if(!std::isfinite(e.second.number()) || e.second.number()<=0)throw std::invalid_argument("invalid profile measurement");
    for(const auto * key:{"htp_round_L512","htp_round_L2048","gpu_B1_per_token_L512","gpu_B2_per_token_L512","gpu_B4_per_token_L512","gpu_B1_per_token_L2048","gpu_B2_per_token_L2048","gpu_B4_per_token_L2048","staging_small_mid"})
        if(!p.GetProfile(key))throw std::invalid_argument(std::string("missing profile ")+key);
    return p;
}
double Profile::FixedBlock(unsigned length,bool output) const {
    if(length>kContextLimit)throw std::invalid_argument("unprofiled context");
    if(!layout_.segmented())return 0;
    return *GetProfile(std::string(output?"coda_L":"prelude_L")+(length<=512?"512":"2048"));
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
