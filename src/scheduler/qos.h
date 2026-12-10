#pragma once
#include "runtime/types.h"

namespace heteroloop {
struct ResourceSample {
    double now_ms=0,scroll_p95_ms=11.07,webgl_p95_ms=22.14,rho_htp=1;
    uint64_t mem_available=8*1024*MiB;
    unsigned thermal=0;
    bool foreground_active=false,probe_known=true,low_memory=false;
};
class QoSMonitor {
public:
    QoS Update(const ResourceSample &);
    QoS tier() const {return tier_;}
private:
    QoS tier_=QoS::GREEN;double recovery_since_=-1,last_time_=-1;QoS candidate_=QoS::GREEN;
};
} // namespace heteroloop
