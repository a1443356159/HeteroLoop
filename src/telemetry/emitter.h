#pragma once
#include "telemetry/json.h"
#include <mutex>
#include <ostream>

namespace heteroloop {
class TelemetryEmitter {
public:
    explicit TelemetryEmitter(std::ostream & s):stream_(s){}
    void Emit(const std::string & event,double monotonic_ms,Json::Object fields={});
private:
    std::ostream & stream_;std::mutex mutex_;uint64_t sequence_=0;
};
} // namespace heteroloop
