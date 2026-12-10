#include "platform/android/probes.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <cerrno>
#include <cstring>
#include <cctype>
#ifdef __ANDROID__
#include <dlfcn.h>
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
std::vector<ThermalZoneConfig> ThermalZoneReader::Plk110Zones() {
    return {{"skin",34.5,35,36,50,1000},{"battery",38,40,40.5,42,1000},{"nsp",52,55,58,85,1000}};
}
ThermalZoneReader::ThermalZoneReader(std::filesystem::path root,std::vector<ThermalZoneConfig> zones):root_(std::move(root)),zones_(std::move(zones)) {
    for(auto & z:zones_)std::transform(z.type.begin(),z.type.end(),z.type.begin(),[](unsigned char c){return char(std::tolower(c));});
    for(const auto & z:zones_)if(z.type.empty()||!std::isfinite(z.raw_units_per_c)||z.raw_units_per_c<=0||
        !std::isfinite(z.light_c)||!std::isfinite(z.moderate_c)||!std::isfinite(z.severe_c)||!std::isfinite(z.critical_c)||
        !(z.light_c<z.moderate_c&&z.moderate_c<z.severe_c&&z.severe_c<z.critical_c))throw std::invalid_argument("thermal zone thresholds");
}
ThermalSample ThermalZoneReader::Read(int status) const {
    if(status<0)status=android_thermal_status();
    ThermalSample s;if(status>=0&&status<=6){s.known=true;s.level=unsigned(status);}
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
            const unsigned l=c>=z.critical_c?4:c>=z.severe_c?3:c>=z.moderate_c?2:c>=z.light_c?1:0;
            s.level=std::max(s.level,l);
        }
    }
    return s;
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
    s.probe_known=fresh&&m.mem_known&&t.known&&std::isfinite(s.rho_htp);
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
