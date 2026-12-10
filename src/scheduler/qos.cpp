#include "scheduler/qos.h"
#include <cmath>

namespace heteroloop {
QoS QoSMonitor::Update(const ResourceSample & s) {
    if(s.now_ms<last_time_)throw std::invalid_argument("resource clock regressed");
    last_time_=s.now_ms;
    QoS desired=QoS::GREEN;
    if(s.low_memory||s.mem_available<uint64_t(policy_.mem_floor_mib)*MiB||s.thermal>=policy_.thermal_urgent_level)desired=QoS::URGENT;
    else if(s.scroll_p95_ms>=policy_.scroll_p95_red_ms||s.webgl_p95_ms>=policy_.webgl_p95_red_ms||s.rho_htp>=policy_.rho_htp_red||(policy_.thermal_red_limit&&s.thermal>=policy_.thermal_red_limit))desired=QoS::RED;
    else if(s.foreground_active||!s.probe_known||s.thermal>=policy_.thermal_yellow_level||s.rho_htp>=policy_.rho_htp_yellow||!std::isfinite(s.rho_htp)||!std::isfinite(s.scroll_p95_ms)||!std::isfinite(s.webgl_p95_ms))desired=QoS::YELLOW;
    if(desired>=tier_){tier_=desired;recovery_since_=-1;return tier_;}
    if(tier_==QoS::URGENT&&(s.mem_available<uint64_t(policy_.mem_reopen_mib)*MiB||s.thermal>=policy_.thermal_urgent_level||s.low_memory)){recovery_since_=-1;return tier_;}
    if(s.rho_htp>=policy_.rho_htp_reopen&&desired==QoS::GREEN){recovery_since_=-1;return tier_;}
    if(recovery_since_<0||candidate_!=desired){recovery_since_=s.now_ms;candidate_=desired;}
    const double cooldown=tier_>=QoS::RED?policy_.cooldown_red_ms:policy_.cooldown_yellow_ms;
    if(s.now_ms-recovery_since_>=cooldown){tier_=desired;recovery_since_=-1;}
    return tier_;
}
} // namespace heteroloop
