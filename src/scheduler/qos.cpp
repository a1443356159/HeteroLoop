#include "scheduler/qos.h"
#include <cmath>

namespace heteroloop {
QoS QoSMonitor::Update(const ResourceSample & s) {
    if(!std::isfinite(s.now_ms)||s.now_ms<0||s.now_ms<last_time_)throw std::invalid_argument("invalid resource clock");
    last_time_=s.now_ms;
    QoS desired=QoS::GREEN;
    const bool tail_required=policy_.scroll_p99_red_ms||policy_.webgl_p99_red_ms||policy_.jank_red_ratio;
    const bool tail=s.tail_known&&(s.frame_count||!s.foreground_active)&&std::isfinite(s.scroll_p99_ms)&&s.scroll_p99_ms>=s.scroll_p95_ms&&
        std::isfinite(s.webgl_p99_ms)&&s.webgl_p99_ms>=s.webgl_p95_ms&&std::isfinite(s.jank_ratio)&&s.jank_ratio>=0&&s.jank_ratio<=1;
    evidence_known_=s.probe_known&&std::isfinite(s.rho_htp)&&s.rho_htp>0&&
        std::isfinite(s.scroll_p95_ms)&&s.scroll_p95_ms>=0&&std::isfinite(s.webgl_p95_ms)&&s.webgl_p95_ms>=0&&
        (!tail_required||tail);
    const auto select=[&](QoS q,const char * reason){desired=q;reason_=reason;};
    if(s.low_memory||s.mem_available<uint64_t(policy_.mem_floor_mib)*MiB)select(QoS::URGENT,"memory_stop");
    else if(s.thermal>=policy_.thermal_urgent_level)select(QoS::URGENT,"thermal_stop");
    else if(s.scroll_p95_ms>=policy_.scroll_p95_red_ms||s.webgl_p95_ms>=policy_.webgl_p95_red_ms)select(QoS::RED,"frame_p95");
    else if(tail&&((policy_.scroll_p99_red_ms&&s.scroll_p99_ms>=policy_.scroll_p99_red_ms)||
        (policy_.webgl_p99_red_ms&&s.webgl_p99_ms>=policy_.webgl_p99_red_ms)))select(QoS::RED,"frame_p99");
    else if(tail&&policy_.jank_red_ratio&&s.jank_ratio>=policy_.jank_red_ratio)select(QoS::RED,"frame_jank");
    else if(s.rho_htp>=policy_.rho_htp_red)select(QoS::RED,"htp_inflation");
    else if(policy_.thermal_red_limit&&s.thermal>=policy_.thermal_red_limit)select(QoS::RED,"thermal_red");
    else if(!evidence_known_)select(QoS::YELLOW,"unknown_evidence");
    else if(s.foreground_active)select(QoS::YELLOW,"foreground_active");
    else if(s.thermal>=policy_.thermal_yellow_level)select(QoS::YELLOW,"thermal_yellow");
    else if(s.rho_htp>=policy_.rho_htp_yellow)select(QoS::YELLOW,"htp_inflation");
    else select(QoS::GREEN,"idle");
    if(desired>=tier_){tier_=desired;recovery_since_=-1;return tier_;}
    if(tier_==QoS::URGENT&&s.mem_available<uint64_t(policy_.mem_reopen_mib)*MiB){reason_="memory_reopen";recovery_since_=-1;return tier_;}
    if(s.rho_htp>=policy_.rho_htp_reopen&&desired==QoS::GREEN){reason_="inflation_reopen";recovery_since_=-1;return tier_;}
    if(recovery_since_<0||candidate_!=desired){recovery_since_=s.now_ms;candidate_=desired;}
    const double cooldown=tier_>=QoS::RED?policy_.cooldown_red_ms:policy_.cooldown_yellow_ms;
    if(s.now_ms-recovery_since_>=cooldown){tier_=desired;recovery_since_=-1;}
    else reason_="cooldown";
    return tier_;
}
} // namespace heteroloop
