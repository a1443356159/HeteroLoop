#include "runtime/device_admission.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>

namespace heteroloop {
DeviceAdmission::DeviceAdmission(Collect c,Clock clock,Trace trace,uint64_t floor,uint64_t reopen)
    :collect_(std::move(c)),clock_(std::move(clock)),trace_(std::move(trace)),floor_(floor),reopen_(std::max(floor,reopen)) {
    if(!collect_||!clock_||floor<DeviceSafetyLimits::memory_floor||reopen<DeviceSafetyLimits::memory_reopen)throw std::invalid_argument("device safety contract");
}
bool DeviceAdmission::Evaluate(const DeviceSafetySample & s,double now,double after) {
    std::lock_guard<std::mutex> lock(mutex_);
    if(!s.complete||!std::isfinite(now)||!std::isfinite(after)||!std::isfinite(s.timestamp_ms)||s.timestamp_ms<=after||
       s.timestamp_ms<=last_admitted_||s.timestamp_ms>now||now-s.timestamp_ms>DeviceSafetyLimits::max_sample_age_ms||
       s.status<0||s.status>1||!std::isfinite(s.battery)||!std::isfinite(s.skin)||!std::isfinite(s.nsp)||
       s.battery<0||s.skin<0||s.nsp<0||s.mem_available<floor_) {paused_=true;return false;}
    if(s.battery>=DeviceSafetyLimits::battery_pause||s.skin>=DeviceSafetyLimits::skin_pause||s.nsp>=DeviceSafetyLimits::nsp_pause)paused_=true;
    if(paused_&&s.battery<=DeviceSafetyLimits::battery_resume&&s.skin<=DeviceSafetyLimits::skin_resume&&
       s.nsp<=DeviceSafetyLimits::nsp_resume&&s.mem_available>=reopen_)paused_=false;
    if(paused_)return false;
    last_admitted_=s.timestamp_ms;return true;
}
DeviceAdmissionResult DeviceAdmission::Acquire(const GraphRequest & r,const std::string & backend,const std::function<bool()> & cancelled) {
    DeviceAdmissionResult result;const auto started=clock_();double after=started;
    for(;;) {
        if(cancelled&&cancelled()){result.cancelled=true;result.reason="cancelled";break;}
        result.after_ms=after;
        const auto probe_start=clock_();result.sample=collect_(after);const auto now=clock_();result.probe_ms+=now-probe_start;
        result.wait_ms=now-started;
        if(cancelled&&cancelled()){result.cancelled=true;result.reason="cancelled";break;}
        result.allowed=Evaluate(result.sample,now,after);
        result.reason=result.allowed?"admitted":"thermal_or_memory_hold";
        if(result.allowed){if(trace_)trace_(r,backend,result);return result;}
        ++result.blocked;
        if(trace_)trace_(r,backend,result);
        if(result.wait_ms>=DeviceSafetyLimits::timeout_ms){result.reason="safety_timeout";break;}
        // Cooling probes remain bounded; there is no fixed per-token delay on
        // the admitted path. A collector request wakes the Android sampler.
        for(unsigned i=0;i<10;++i){if(cancelled&&cancelled())break;std::this_thread::sleep_for(std::chrono::milliseconds(10));}
        after=clock_();
    }
    result.wait_ms=clock_()-started;if(trace_)trace_(r,backend,result);return result;
}
} // namespace heteroloop
