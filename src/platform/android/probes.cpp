#include "platform/android/probes.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <cerrno>
#include <cstring>
#include <cctype>
#include <regex>
#include <set>
#if defined(_WIN32) && !defined(__ANDROID__)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#ifdef __ANDROID__
#include <dlfcn.h>
#endif
#if defined(__ANDROID__) && !defined(_WIN32)
#include <poll.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
extern char ** environ;
#endif
#if defined(__unix__) || defined(__ANDROID__)
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <time.h>
#endif
namespace heteroloop {
double MonotonicMs() {
#if defined(__unix__) || defined(__ANDROID__)
    timespec t{};if(clock_gettime(CLOCK_MONOTONIC,&t)!=0)throw std::runtime_error("monotonic clock");
    return double(t.tv_sec)*1000+double(t.tv_nsec)/1000000;
#else
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}
namespace {
int android_thermal_status() {
#ifdef __ANDROID__
    struct Api {
        void * lib=dlopen("libandroid.so",RTLD_NOW|RTLD_LOCAL);
        void * manager=nullptr;
        using Acquire=void * (*)();using Status=int (*)(void *);using Release=void (*)(void *);
        Status status=nullptr;Release release=nullptr;
        Api(){if(lib){auto acquire=reinterpret_cast<Acquire>(dlsym(lib,"AThermal_acquireManager"));status=reinterpret_cast<Status>(dlsym(lib,"AThermal_getCurrentThermalStatus"));release=reinterpret_cast<Release>(dlsym(lib,"AThermal_releaseManager"));if(acquire&&status&&release)manager=acquire();}}
        ~Api(){if(manager)release(manager);if(lib)dlclose(lib);}
    };
    static Api api;if(api.manager)return api.status(api.manager);
#endif
    return -1;
}
std::map<std::string,uint64_t> read_kib(const std::filesystem::path & p) {
    std::ifstream in(p);std::string line;std::map<std::string,uint64_t> values;
    while(std::getline(in,line)){
        std::istringstream s(line);std::string key,n,unit,extra;
        if(!(s>>key>>n>>unit)||unit!="kB"||(s>>extra)||n.empty()||n.find_first_not_of("0123456789")!=std::string::npos)continue;
        try{const auto k=std::stoull(n);if(k<=UINT64_MAX/1024)values[key]=k*1024;}catch(const std::exception &){}
    }
    return values;
}
}
ProcMemSample ProcMemReader::Read() const {
    ProcMemSample s;const auto m=read_kib(root_/"meminfo"),p=read_kib(root_/"self/smaps_rollup");
    auto a=m.find("MemAvailable:");if(a!=m.end()){s.mem_known=true;s.mem_available=a->second;}
    s.smaps_known=p.count("Pss:")&&p.count("Rss:")&&p.count("Private_Dirty:");
    if(s.smaps_known){s.pss=p.at("Pss:");s.rss=p.at("Rss:");s.private_dirty=p.at("Private_Dirty:");}return s;
}
ProcMemSample ReadSystemMemory() {
#if defined(_WIN32) && !defined(__ANDROID__)
    MEMORYSTATUSEX status{};status.dwLength=sizeof(status);ProcMemSample s;
    if(GlobalMemoryStatusEx(&status)){s.mem_known=true;s.mem_available=status.ullAvailPhys;}
    return s;
#else
    return ProcMemReader{}.Read();
#endif
}
std::vector<ThermalZoneConfig> ThermalZoneReader::Plk110Zones() {
    return {{"skin",34.5,35,36,43,1000},{"battery",38,39.5,40,40.5,1000},{"nsp",52,55,58,60,1000}};
}
ThermalZoneReader::ThermalZoneReader(std::filesystem::path root,std::vector<ThermalZoneConfig> zones):root_(std::move(root)),zones_(std::move(zones)) {
    for(auto & z:zones_)std::transform(z.type.begin(),z.type.end(),z.type.begin(),[](unsigned char c){return char(std::tolower(c));});
    for(const auto & z:zones_)if(z.type.empty()||!std::isfinite(z.raw_units_per_c)||z.raw_units_per_c<=0||
        !std::isfinite(z.light_c)||!std::isfinite(z.moderate_c)||!std::isfinite(z.severe_c)||!std::isfinite(z.critical_c)||
        !(z.light_c<z.moderate_c&&z.moderate_c<z.severe_c&&z.severe_c<z.critical_c))throw std::invalid_argument("thermal zone thresholds");
}
ThermalSample ThermalZoneReader::Read(int status) const {
    if(status<0)status=android_thermal_status();
    ThermalSample s;s.monotonic_ms=MonotonicMs();s.source="sysfs+android_status";
    if(status>=0&&status<=6){s.known=true;s.level=unsigned(status);s.android_status=status;}
    std::set<std::string> seen;
    std::error_code ec;
    for(std::filesystem::directory_iterator i(root_,ec),end;i!=end&&!ec;i.increment(ec)){
        if(i->path().filename().string().rfind("thermal_zone",0)!=0)continue;
        std::ifstream type_file(i->path()/"type");std::string type;std::getline(type_file,type);
        auto lower=type;std::transform(lower.begin(),lower.end(),lower.begin(),[](unsigned char c){return char(std::tolower(c));});
        for(const auto & z:zones_){
            if(lower.find(z.type)==std::string::npos)continue;
            std::ifstream temp(i->path()/"temp");double raw=0;std::string extra;
            if(!(temp>>raw)||(temp>>extra)||!std::isfinite(raw))continue;
            const auto c=raw/z.raw_units_per_c;if(c< -40||c>150)continue;
            s.known=true;s.celsius[type]=c;
            seen.insert(z.type);
            const unsigned l=c>=z.critical_c?4:c>=z.severe_c?3:c>=z.moderate_c?2:c>=z.light_c?1:0;
            s.level=std::max(s.level,l);
        }
    }
    s.sensor_complete=seen.size()==zones_.size();
    return s;
}
ThermalSample ThermalZoneReader::FromHalDump(const std::string & dump) const {
    ThermalSample s;s.monotonic_ms=MonotonicMs();s.source="thermalservice";
    std::smatch status;static const std::regex status_pattern(R"(Thermal Status:\s*([0-6])\b)");
    if(std::regex_search(dump,status,status_pattern)){s.android_status=std::stoi(status[1]);s.level=unsigned(s.android_status);s.known=true;}
    const auto begin=dump.find("Current temperatures from HAL:");
    if(begin==std::string::npos)return s; // cached/history/override values are not current HAL evidence
    const auto end=dump.find("Current cooling devices",begin);
    const auto current=dump.substr(begin,end==std::string::npos?end:end-begin);
    static const std::regex pattern(R"(Temperature\{mValue=([-+0-9.eE]+),\s*mType=\d+,\s*mName=([^,}]+))");
    std::set<std::string> seen;
    for(std::sregex_iterator i(current.begin(),current.end(),pattern),last;i!=last;++i) {
        const auto name=(*i)[2].str();auto lower=name;
        std::transform(lower.begin(),lower.end(),lower.begin(),[](unsigned char c){return char(std::tolower(c));});
        double c;try{size_t used=0;const auto value=(*i)[1].str();c=std::stod(value,&used);if(used!=value.size())continue;}catch(const std::exception &){continue;}
        if(!std::isfinite(c)||c< -40||c>150)continue;
        for(const auto & z:zones_)if(lower.find(z.type)!=std::string::npos) {
            s.celsius[name]=c;s.known=true;seen.insert(z.type);
            const unsigned level=c>=z.critical_c?4:c>=z.severe_c?3:c>=z.moderate_c?2:c>=z.light_c?1:0;
            s.level=std::max(s.level,level);
        }
    }
    s.sensor_complete=seen.size()==zones_.size();return s;
}
namespace {
std::string current_hal_dump() {
#if defined(__ANDROID__) && !defined(_WIN32)
    int fds[2];if(pipe2(fds,O_CLOEXEC)!=0)return {};
    if(fcntl(fds[0],F_SETFL,O_NONBLOCK)<0){close(fds[0]);close(fds[1]);return {};}
    char name[]="dumpsys",service[]="thermalservice";char * args[]={name,service,nullptr};
    const auto parent=getpid();const auto pid=fork();
    if(pid==0) {
        // Only async-signal-safe syscall work between fork and exec. A killed
        // CLI must not leave an unbounded thermalservice child behind.
        if(prctl(PR_SET_PDEATHSIG,SIGKILL)!=0||getppid()!=parent)_exit(127);
        if(dup2(fds[1],STDOUT_FILENO)<0)_exit(127);
        close(fds[0]);close(fds[1]);execve("/system/bin/dumpsys",args,environ);_exit(127);
    }
    close(fds[1]);if(pid<0){close(fds[0]);return {};}
    std::string text;int status=0;bool reaped=false;const auto deadline=MonotonicMs()+1200;
    while(MonotonicMs()<deadline&&text.size()<65536) {
        pollfd poller{fds[0],POLLIN,0};(void)poll(&poller,1,50);
        char data[4096];ssize_t n;
        while((n=read(fds[0],data,sizeof(data)))>0){text.append(data,size_t(n));if(text.size()>=65536)break;}
        if(waitpid(pid,&status,WNOHANG)==pid){
            reaped=true;
            while(text.size()<65536&&(n=read(fds[0],data,sizeof(data)))>0)text.append(data,size_t(n));
            break;
        }
    }
    close(fds[0]);
    if(!reaped){kill(pid,SIGKILL);while(waitpid(pid,&status,0)<0&&errno==EINTR){}return {};}
    if(text.size()>=65536||!WIFEXITED(status)||WEXITSTATUS(status)!=0)return {};
    return text;
#else
    return {};
#endif
}
}
ThermalMonitor::ThermalMonitor(ThermalZoneReader reader) {
    thread_=std::thread([this,reader=std::move(reader)] {
        std::unique_lock<std::mutex> lock(mutex_);
        while(!stop_) {
            requested_=false;lock.unlock();ThermalSample sample;const auto collection_started=MonotonicMs();
            try{sample=reader.Read();if(!sample.sensor_complete){const auto dump=current_hal_dump();if(!dump.empty()){
                auto hal=reader.FromHalDump(dump);hal.level=std::max(hal.level,sample.level);
                for(const auto & v:sample.celsius)if(!hal.celsius.count(v.first))hal.celsius.insert(v);
                sample=std::move(hal);
            }}}catch(const std::exception &){sample={};}
            sample.collection_started_ms=collection_started;lock.lock();latest_=std::move(sample);wake_.notify_all();wake_.wait_for(lock,std::chrono::milliseconds(1000),[this]{return stop_||requested_;});
        }
    });
}
ThermalMonitor::~ThermalMonitor(){ {std::lock_guard<std::mutex> lock(mutex_);stop_=true;}wake_.notify_all();thread_.join();}
ThermalSample ThermalMonitor::Read() const {
    std::lock_guard<std::mutex> lock(mutex_);auto result=latest_;
    if(result.monotonic_ms<0||MonotonicMs()-result.monotonic_ms>3000){result.known=false;result.sensor_complete=false;}
    return result;
}
ThermalSample ThermalMonitor::WaitAfter(double after,double timeout) {
    if(!std::isfinite(after)||!std::isfinite(timeout)||timeout<=0||timeout>3000)throw std::invalid_argument("thermal wait bounds");
    std::unique_lock<std::mutex> lock(mutex_);
    requested_=true;wake_.notify_all();
    if(!wake_.wait_for(lock,std::chrono::duration<double,std::milli>(timeout),[&]{return stop_||latest_.collection_started_ms>after;}))return {};
    return latest_;
}
std::shared_ptr<DeviceAdmission> MakeAndroidDeviceAdmission(uint64_t floor,DeviceAdmission::Trace trace,std::shared_ptr<ThermalMonitor> monitor,uint64_t reopen) {
    if(!monitor)monitor=std::make_shared<ThermalMonitor>();
    return std::make_shared<DeviceAdmission>([monitor](double after){
        const auto t=monitor->WaitAfter(after);const auto mem=ProcMemReader{}.Read();
        DeviceSafetySample s;s.complete=t.known&&t.sensor_complete&&mem.mem_known;s.status=t.android_status;
        s.timestamp_ms=t.collection_started_ms;s.mem_available=mem.mem_available;
        for(const auto & entry:t.celsius){
            auto name=entry.first;std::transform(name.begin(),name.end(),name.begin(),[](unsigned char c){return char(std::tolower(c));});
            for(auto field:{std::pair<const char *,double *>{"battery",&s.battery},{"skin",&s.skin},{"nsp",&s.nsp}})
                if(name.find(field.first)!=std::string::npos)*field.second=std::isfinite(*field.second)?std::max(*field.second,entry.second):entry.second;
        }
        return s;
    },MonotonicMs,std::move(trace),floor,reopen);
}
bool HtpInflationTracker::Calibrate(unsigned l,double base) {
    if(!l||l>2048||!std::isfinite(base)||base<=0)return false;
    const double expected=profile_.HtpRound(l);
    std::lock_guard<std::mutex> lock(mutex_);calibration_[l<=512?512:2048]=base/expected;ratios_.clear();return true;
}
bool HtpInflationTracker::Observe(unsigned l,double observed,unsigned rounds) {
    if(!l||l>2048||!rounds||rounds>4||!std::isfinite(observed)||observed<=0)return false;
    std::lock_guard<std::mutex> lock(mutex_);const auto it=calibration_.find(l<=512?512:2048);
    if(it==calibration_.end()){ratios_.clear();return false;}
    ratios_.push_back(observed/(profile_.HtpRound(l)*it->second*rounds));if(ratios_.size()>5)ratios_.pop_front();return true;
}
double HtpInflationTracker::rho() const {
    std::lock_guard<std::mutex> lock(mutex_);if(ratios_.empty())return std::numeric_limits<double>::quiet_NaN();
    auto v=std::vector<double>(ratios_.begin(),ratios_.end());std::sort(v.begin(),v.end());return v[v.size()/2];
}
bool HtpInflationTracker::known() const {return std::isfinite(rho());}
ForegroundFrameProbe::ForegroundFrameProbe(double t):timeout_(t){if(!std::isfinite(t)||t<=0)throw std::invalid_argument("probe timeout");}
ForegroundFrameProbe::~ForegroundFrameProbe(){
#if defined(__unix__) || defined(__ANDROID__)
    if(fd_>=0)close(fd_);
    if(!bound_path_.empty())unlink(bound_path_.c_str());
#endif
}
bool ForegroundFrameProbe::Open(const std::string & path,std::string & error) {
#if defined(__unix__) || defined(__ANDROID__)
    if(fd_>=0){error="probe already open";return false;}
    sockaddr_un address{};address.sun_family=AF_UNIX;
    if(path.empty()||path.size()>=sizeof(address.sun_path)){error="invalid UNIX socket path";return false;}
    const int fd=socket(AF_UNIX,SOCK_DGRAM,0);if(fd<0){error=std::strerror(errno);return false;}
    if(fcntl(fd,F_SETFL,O_NONBLOCK)<0||fcntl(fd,F_SETFD,FD_CLOEXEC)<0){error=std::strerror(errno);close(fd);return false;}
    std::memcpy(address.sun_path,path.c_str(),path.size()+1);
    // Never unlink an existing socket/file owned by another producer.
    if(bind(fd,reinterpret_cast<sockaddr *>(&address),sizeof(address))<0){error=std::strerror(errno);close(fd);return false;}
    fd_=fd;bound_path_=path;error.clear();return true;
#else
    (void)path;error="UNIX datagram probe unavailable on this host; use Receive fixtures";return false;
#endif
}
bool ForegroundFrameProbe::Receive(const std::string & packet,double now) {
    std::lock_guard<std::mutex> lock(mutex_);
    try{
        if(packet.size()>4096||!std::isfinite(now)||now<0)throw std::invalid_argument("packet bounds");
        const auto j=Json::Parse(packet);
        if(j.object().size()!=5||j.at("v").number()!=1)throw std::invalid_argument("frame protocol version");
        const double ts=j.at("monotonic_ms").number(),a=j.at("scroll_p95_ms").number(),b=j.at("webgl_p95_ms").number();
        const bool active=j.at("foreground_active").boolean();
        if(!std::isfinite(ts)||!std::isfinite(a)||!std::isfinite(b)||ts<0||ts>now||now-ts>timeout_||ts<timestamp_||a<0||b<0||a>60000||b>60000)throw std::invalid_argument("invalid or stale frame packet");
        timestamp_=ts;scroll_=a;webgl_=b;active_=active;valid_=true;return true;
    }catch(const std::exception &){valid_=false;return false;}
}
void ForegroundFrameProbe::Poll(double now) {
#if defined(__unix__) || defined(__ANDROID__)
    if(fd_<0)return;
    for(unsigned i=0;i<16;++i){char buf[4097];const auto n=recv(fd_,buf,sizeof(buf),MSG_DONTWAIT);
        if(n<0){if(errno!=EAGAIN&&errno!=EWOULDBLOCK&&errno!=EINTR){std::lock_guard<std::mutex> lock(mutex_);valid_=false;}break;}
        Receive(std::string(buf,size_t(n)),now);
    }
#else
    (void)now;
#endif
}
ResourceSample ForegroundFrameProbe::Sample(double now,const ProcMemSample & m,const ThermalSample & t,const HtpInflationTracker & h) const {
    ResourceSample s;s.now_ms=now;s.mem_available=m.mem_available;s.low_memory=!m.mem_known;s.thermal=t.level;s.rho_htp=h.rho();
    std::lock_guard<std::mutex> lock(mutex_);const bool fresh=valid_&&std::isfinite(now)&&now>=timestamp_&&now-timestamp_<=timeout_;
    s.probe_known=fresh&&m.mem_known&&t.known&&t.sensor_complete&&std::isfinite(s.rho_htp);
    s.scroll_p95_ms=fresh?scroll_:std::numeric_limits<double>::quiet_NaN();s.webgl_p95_ms=fresh?webgl_:std::numeric_limits<double>::quiet_NaN();
    s.foreground_active=fresh&&active_;s.foreground_timestamp_ms=timestamp_;return s;
}
ProbeSamplerThread::ProbeSamplerThread(double epoch,std::function<ResourceSample()> collect) {
    if(!std::isfinite(epoch)||epoch<=0||!collect)throw std::invalid_argument("sampler configuration");
    thread_=std::thread([this,epoch,collect=std::move(collect)]{
        std::unique_lock<std::mutex> lock(mutex_);
        while(!stop_){lock.unlock();ResourceSample s;
            try{s=collect();}catch(const std::exception &){s.now_ms=MonotonicMs();s.probe_known=false;s.low_memory=true;}
            lock.lock();latest_=s;ready_=true;wake_.wait_for(lock,std::chrono::duration<double,std::milli>(epoch),[this]{return stop_;});
        }
    });
}
ProbeSamplerThread::~ProbeSamplerThread(){{std::lock_guard<std::mutex> lock(mutex_);stop_=true;}wake_.notify_all();if(thread_.joinable())thread_.join();}
bool ProbeSamplerThread::TakeLatest(ResourceSample & s){std::lock_guard<std::mutex> lock(mutex_);if(!ready_)return false;s=latest_;ready_=false;return true;}
}
