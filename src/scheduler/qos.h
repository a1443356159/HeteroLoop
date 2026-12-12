#pragma once
#include "runtime/types.h"
#include "runtime/policy.h"

namespace heteroloop {
struct ResourceSample {
    double now_ms=0,scroll_p95_ms=11.07,webgl_p95_ms=22.14,rho_htp=1;
    uint64_t mem_available=8*1024*MiB;
    unsigned thermal=0;
    bool foreground_active=false,probe_known=true,low_memory=false;
    double foreground_timestamp_ms=-1;
    bool tail_known=false;
    double scroll_p99_ms=0,webgl_p99_ms=0,jank_ratio=0,jank_threshold_ms=0;
    unsigned frame_count=0;
};
class QoSMonitor {
public:
    explicit QoSMonitor(PolicyConfig p={}):policy_(std::move(p)){policy_.Validate();}
    QoS Update(const ResourceSample &);
    QoS tier() const {return tier_;}
    const char * reason() const {return reason_;}
    bool evidence_known() const {return evidence_known_;}
private:
    bool evidence_known_=false;
    const char * reason_="initial";
    PolicyConfig policy_;
    QoS tier_=QoS::GREEN;double recovery_since_=-1,last_time_=-1;QoS candidate_=QoS::GREEN;
};
} // namespace heteroloop
