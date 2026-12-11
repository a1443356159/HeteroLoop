#pragma once
#include "runtime/types.h"
#include <functional>
#include <mutex>
#include <limits>

namespace heteroloop {
struct DeviceSafetyLimits {
    static constexpr uint64_t memory_floor=1536*MiB,memory_reopen=2048*MiB;
    static constexpr double battery_stop=40.5,skin_stop=43,nsp_stop=60;
    static constexpr double battery_pause=39.5,skin_pause=41,nsp_pause=52;
    static constexpr double battery_resume=38.5,skin_resume=39.5,nsp_resume=45;
    static constexpr double timeout_ms=120000,max_sample_age_ms=2000;
};
struct DeviceSafetySample {
    bool complete=false;
    int status=-1;
    double timestamp_ms=-1,battery=std::numeric_limits<double>::quiet_NaN(),skin=battery,nsp=battery;
    uint64_t mem_available=0;
};
struct DeviceAdmissionResult {
    bool allowed=false,cancelled=false;
    double wait_ms=0,probe_ms=0,after_ms=-1;
    unsigned blocked=0;
    DeviceSafetySample sample;
    std::string reason;
};
// Shared by both real backend owners. Collector/clock injection keeps host tests
// independent of Android; no policy flag can relax the physical limits.
class DeviceAdmission {
public:
    using Clock=std::function<double()>;
    using Collect=std::function<DeviceSafetySample(double)>;
    using Trace=std::function<void(const GraphRequest &,const std::string &,const DeviceAdmissionResult &)>;
    DeviceAdmission(Collect,Clock,Trace={},uint64_t floor=DeviceSafetyLimits::memory_floor,uint64_t reopen=DeviceSafetyLimits::memory_reopen);
    DeviceAdmissionResult Acquire(const GraphRequest &,const std::string &,const std::function<bool()> & cancelled);
    bool Evaluate(const DeviceSafetySample &,double now,double after);
private:
    Collect collect_;Clock clock_;Trace trace_;
    uint64_t floor_,reopen_;
    std::mutex mutex_;
    bool paused_=false;
    double last_admitted_=-1;
};
} // namespace heteroloop
