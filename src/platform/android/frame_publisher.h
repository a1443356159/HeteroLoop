#pragma once
#include <array>
#include <deque>
#include <mutex>
#include <string>

namespace heteroloop {
enum class FrameSource { Scroll, WebGL };
// App-side producer. Record actual presentation timestamps on the frame
// callback. Summarize and send from the application's telemetry thread.
class FramePublisher {
public:
    explicit FramePublisher(double jank_threshold_ms,double window_ms=1000);
    bool OnFrame(FrameSource,double monotonic_ms);
    void Pause(FrameSource); // never count time spent off-screen as a frame
    std::string Packet(double now_ms,bool active) const;
    bool Publish(const std::string & socket_path,double now_ms,bool active) const;
private:
    struct Frame {double end_ms,duration_ms;};
    struct Stream {double previous=-1;std::deque<Frame> samples;};
    mutable std::mutex mutex_;
    std::array<Stream,2> streams_;
    double threshold_,window_;
};
}
