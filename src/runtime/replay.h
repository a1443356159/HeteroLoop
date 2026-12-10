#pragma once
#include "scheduler/coordinator.h"
#include "telemetry/emitter.h"

namespace heteroloop {
struct ReplaySummary {
    std::string trace,load;unsigned ablation=5,tokens=0,repairs=0,waste=0,gpu_batches=0,htp_batches=0,barrier_misses=0;
    double completion_ms=0,resume_stall_ms=0;
    uint64_t final_seq=0;bool strict_pass=false;
    Json ToJson() const;
};
ReplaySummary RunReplay(const Profile &,const std::string & trace,unsigned ablation,const std::string & load,TelemetryEmitter * emitter=nullptr,double tool_window_override=-1,std::optional<FeatureFlags> flags_override={});
} // namespace heteroloop
