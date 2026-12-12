#include "platform/android/frame_publisher.h"
#include "telemetry/json.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#if defined(__unix__) || defined(__ANDROID__)
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <fcntl.h>
#endif

namespace heteroloop {
FramePublisher::FramePublisher(double threshold,double window):threshold_(threshold),window_(window){
    if(!std::isfinite(threshold)||threshold<=0||threshold>60000||!std::isfinite(window)||window<=0||window>60000)
        throw std::invalid_argument("invalid frame window or jank threshold");
}
bool FramePublisher::OnFrame(FrameSource source,double now){
    if(!std::isfinite(now)||now<0)return false;
    std::lock_guard<std::mutex> lock(mutex_);
    auto & stream=streams_.at(static_cast<size_t>(source));
    if(now<=stream.previous)return false;
    if(stream.previous>=0&&now-stream.previous<=60000){
        stream.samples.push_back({now,now-stream.previous});
        while(stream.samples.size()>512||stream.samples.front().end_ms<now-window_)stream.samples.pop_front();
    }
    stream.previous=now;
    return true;
}
void FramePublisher::Pause(FrameSource source){
    std::lock_guard<std::mutex> lock(mutex_);
    streams_.at(static_cast<size_t>(source))=Stream{};
}
std::string FramePublisher::Packet(double now,bool active) const {
    if(!std::isfinite(now)||now<0)return {};
    std::array<std::vector<double>,2> times;
    double latest=-1;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for(size_t i=0;i<streams_.size();++i)for(const auto & f:streams_[i].samples){
            if(f.end_ms>now||f.end_ms<now-window_)continue;
            times[i].push_back(f.duration_ms);
            latest=std::max(latest,f.end_ms);
        }
    }
    if(active&&latest<0)return {}; // never report a quiet window from missing callbacks
    unsigned jank=0;
    for(auto & values:times){
        std::sort(values.begin(),values.end());
        jank+=unsigned(values.end()-std::upper_bound(values.begin(),values.end(),threshold_));
    }
    const auto quantile=[&](size_t i,unsigned p){
        const auto & values=times[i];
        return values.empty()?0.0:values[(values.size()*p+99)/100-1];
    };
    return Json(Json::Object{{"v",2},{"monotonic_ms",active?latest:now},{"foreground_active",active},
        {"scroll_p95_ms",quantile(0,95)},{"scroll_p99_ms",quantile(0,99)},
        {"webgl_p95_ms",quantile(1,95)},{"webgl_p99_ms",quantile(1,99)},
        {"frame_count",int(times[0].size()+times[1].size())},{"jank_count",int(jank)},
        {"jank_threshold_ms",threshold_}}).Dump();
}
bool FramePublisher::Publish(const std::string & path,double now,bool active) const {
#if defined(__unix__) || defined(__ANDROID__)
    sockaddr_un address{};address.sun_family=AF_UNIX;
    if(path.empty()||path.size()>=sizeof(address.sun_path)||path.find('\0')!=std::string::npos)return false;
    const auto packet=Packet(now,active);if(packet.empty())return false;
    std::memcpy(address.sun_path,path.c_str(),path.size()+1);
    const int fd=socket(AF_UNIX,SOCK_DGRAM,0);if(fd<0)return false;
    const bool sent=fcntl(fd,F_SETFD,FD_CLOEXEC)==0&&
        sendto(fd,packet.data(),packet.size(),MSG_DONTWAIT,reinterpret_cast<sockaddr *>(&address),sizeof(address))==ssize_t(packet.size());
    close(fd);return sent;
#else
    (void)path;(void)now;(void)active;return false;
#endif
}
}
