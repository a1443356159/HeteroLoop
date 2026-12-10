#pragma once
#include "scheduler/coordinator.h"
#include "telemetry/emitter.h"

namespace heteroloop {
struct ReplaySummary {
    std::string trace,load;unsigned ablation=5,tokens=0,repairs=0,waste=0,gpu_batches=0,htp_batches=0,barrier_misses=0;
    double completion_ms=0,resume_stall_ms=0;
    unsigned debt_spans=0,peak_debt=0,final_debt=0,graph_builds=0,graph_hits=0,dmabuf_transfers=0,staging_transfers=0;
    uint64_t final_seq=0;bool strict_pass=false,native_strict_pass=false;
    std::string effective_read_mode="strict";
    Json ToJson() const;
};
ReplaySummary RunReplay(const Profile &,const std::string & trace,unsigned ablation,const std::string & load,TelemetryEmitter * emitter=nullptr,double tool_window_override=-1,std::optional<FeatureFlags> flags_override={},std::optional<PolicyConfig> policy_override={});
} // namespace heteroloop
