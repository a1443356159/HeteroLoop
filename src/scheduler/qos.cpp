#include "scheduler/qos.h"
#include <cmath>

namespace heteroloop {
QoS QoSMonitor::Update(const ResourceSample & s) {
    if(s.now_ms<last_time_)throw std::invalid_argument("resource clock regressed");
    last_time_=s.now_ms;
    QoS desired=QoS::GREEN;
    if(s.low_memory||s.mem_available<1536*MiB||s.thermal>=4)desired=QoS::URGENT;
    else if(s.scroll_p95_ms>=22.14||s.webgl_p95_ms>=33.21||s.rho_htp>=1.25)desired=QoS::RED;
    else if(s.foreground_active||!s.probe_known||s.thermal==3||s.rho_htp>=1.12||!std::isfinite(s.rho_htp)||!std::isfinite(s.scroll_p95_ms)||!std::isfinite(s.webgl_p95_ms))desired=QoS::YELLOW;
    if(desired>=tier_){tier_=desired;recovery_since_=-1;return tier_;}
    if(tier_==QoS::URGENT&&(s.mem_available<2048*MiB||s.thermal>=4||s.low_memory)){recovery_since_=-1;return tier_;}
    if(s.rho_htp>=1.10&&desired==QoS::GREEN){recovery_since_=-1;return tier_;}
    if(recovery_since_<0||candidate_!=desired){recovery_since_=s.now_ms;candidate_=desired;}
    const double cooldown=tier_>=QoS::RED?400:250;
    if(s.now_ms-recovery_since_>=cooldown){tier_=desired;recovery_since_=-1;}
    return tier_;
}
} // namespace heteroloop
