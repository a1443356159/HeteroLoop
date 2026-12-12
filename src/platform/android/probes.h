#pragma once
#include "runtime/profile.h"
#include "runtime/device_admission.h"
#include "scheduler/qos.h"
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
namespace heteroloop {
double MonotonicMs();
struct ProcMemSample {
    uint64_t mem_available=0,pss=0,rss=0,private_dirty=0;
    bool mem_known=false,smaps_known=false;
};
ProcMemSample ReadSystemMemory();
ProcMemSample ReadAvailableMemory();
class ProcMemReader {
public:
    explicit ProcMemReader(std::filesystem::path root="/proc"):root_(std::move(root)){}
    ProcMemSample Read() const;
private:
    std::filesystem::path root_;
};
// Thresholds are Celsius. Android status is 0..6 (NONE through SHUTDOWN).
// Type matching avoids unstable thermal_zone indices across boots.
struct ThermalZoneConfig {
    std::string type;
    double light_c=40,moderate_c=43,severe_c=46,critical_c=50;
    double raw_units_per_c=1000;
};
struct ThermalSample {
    unsigned level=0;bool known=false,sensor_complete=false;
    int android_status=-1;
    double monotonic_ms=-1,collection_started_ms=-1;
    std::string source="unknown";
    std::map<std::string,double> celsius;
};
class ThermalZoneReader {
public:
    explicit ThermalZoneReader(std::filesystem::path root="/sys/class/thermal",std::vector<ThermalZoneConfig> zones=Plk110Zones());
    static std::vector<ThermalZoneConfig> Plk110Zones();
    ThermalSample Read(int android_status=-1) const;
    ThermalSample FromHalDump(const std::string &) const;
private:
    std::filesystem::path root_;std::vector<ThermalZoneConfig> zones_;
};
// Sysfs first; Android shell HAL fallback runs on this collector thread only,
// with a bounded owned child process, never on the coordinator's decode path.
class ThermalMonitor {
public:
    explicit ThermalMonitor(ThermalZoneReader reader=ThermalZoneReader{});
    ~ThermalMonitor();
    ThermalSample Read() const;
    ThermalSample WaitAfter(double monotonic_ms,double timeout_ms=2000);
private:
    mutable std::mutex mutex_;std::condition_variable wake_;std::thread thread_;
    bool stop_=false,requested_=false;ThermalSample latest_;
};
std::shared_ptr<DeviceAdmission> MakeAndroidDeviceAdmission(uint64_t memory_floor,DeviceAdmission::Trace trace={},std::shared_ptr<ThermalMonitor> monitor={},uint64_t reopen=DeviceSafetyLimits::memory_reopen);
class HtpInflationTracker {
public:
    explicit HtpInflationTracker(Profile profile):profile_(std::move(profile)){}
    // Only matched, uncontended, single-round reference samples calibrate a bucket.
    bool Calibrate(unsigned length,double base_ms);
    bool Observe(unsigned length,double observed_ms,unsigned rounds=1);
    // Packaged Android CLI measurements, keyed by actual graph shape.
    void LoadClean(const Json & baseline,const Json & manifest,unsigned capacity,bool graph_cache);
    bool ObserveDecode(const StagedResult &,unsigned first_depth,double now_ms,double timeout_ms);
    double RecentRho(double now_ms,double timeout_ms) const;
    double rho() const;
    bool known() const;
private:
    Profile profile_;mutable std::mutex mutex_;
    std::map<unsigned,double> calibration_;std::deque<double> ratios_;
    std::map<std::string,double> clean_;
    std::string last_shape_;
    double observed_ms_=-1;
    bool cache_=true;
};
class ForegroundFrameProbe {
public:
    explicit ForegroundFrameProbe(double timeout_ms=1000);
    ~ForegroundFrameProbe();
    ForegroundFrameProbe(const ForegroundFrameProbe &)=delete;
    ForegroundFrameProbe & operator=(const ForegroundFrameProbe &)=delete;
    bool Open(const std::string & path,std::string & error);
    // One JSON datagram, v=1 or v=2, monotonic_ms in CLOCK_MONOTONIC milliseconds.
    bool Receive(const std::string & packet,double now_ms);
    void Poll(double now_ms); // bounded drain, MSG_DONTWAIT; no shell commands
    ResourceSample Sample(double now_ms,const ProcMemSample &,const ThermalSample &,const HtpInflationTracker &) const;
private:
    double timeout_;int fd_=-1;std::string bound_path_;
    mutable std::mutex mutex_;bool valid_=false,active_=false;
    double timestamp_=-1,scroll_=0,webgl_=0;
    bool tails_=false;
    double scroll99_=0,webgl99_=0,jank_=0,jank_threshold_=0;
    unsigned frames_=0;
};
// Repeated coordinator polls can see one datagram many times. Count distinct
// producer timestamps, and only pair signals actually observed together.
class FrameCoverage {
public:
    void Observe(const ResourceSample &);
    Json::Object Summary() const;
private:
    unsigned polls_=0,active_=0,paired_=0,tails_=0,paired_tails_=0;
    double last_active_=-1,last_paired_=-1,last_tail_=-1,last_paired_tail_=-1;
};
// Single-slot mailbox: collector never calls the coordinator or ObserveResources.
// Drain and deliver from the coordinator thread; old pending samples are coalesced.
class ProbeSamplerThread {
public:
    ProbeSamplerThread(double epoch_ms,std::function<ResourceSample()> collect);
    ~ProbeSamplerThread();
    bool TakeLatest(ResourceSample &);
private:
    std::mutex mutex_;std::condition_variable wake_;std::thread thread_;
    bool stop_=false,ready_=false;ResourceSample latest_;
};
}
