#pragma once
#include "telemetry/json.h"
#include <cstddef>

namespace heteroloop {
struct FeatureFlags {
    bool adaptive_depth=true,demand_admission=true,resource_admission=true,hetero_repair=true,htp_full=false,profile_only=false;
    static FeatureFlags Ablation(unsigned b);
};
struct PolicyConfig {
#define HL_BOOL(n,v) bool n=v;
#define HL_UINT(n,v,lo,hi) unsigned n=v;
#define HL_SIZE(n,v,lo,hi) size_t n=v;
#define HL_DOUBLE(n,v,lo,hi) double n=v;
#define HL_STRING(n,v) std::string n=v;
#include "runtime/policy_fields.inc"
#undef HL_BOOL
#undef HL_UINT
#undef HL_SIZE
#undef HL_DOUBLE
#undef HL_STRING
    void Validate() const;
    Json ToJson() const;
    // Apply partial objects transactionally. Unknown keys/types/ranges are errors.
    void Apply(const Json &);
    void Set(const std::string & key,const Json & value);
    static PolicyConfig Load(const std::string & path);
    static PolicyConfig Ablation(unsigned b);
    FeatureFlags Flags() const;
    void SetFlags(const FeatureFlags &);
    bool TimingReady(unsigned position,unsigned length,bool tool_wait,bool deep_read,bool predicted_deep) const;
};
} // namespace heteroloop
