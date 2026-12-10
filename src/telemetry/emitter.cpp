#include "telemetry/emitter.h"

namespace heteroloop {
void TelemetryEmitter::Emit(const std::string & event,double t,Json::Object fields) {
    std::lock_guard<std::mutex> lock(mutex_);
    fields["event"]=event;fields["monotonic_ms"]=t;fields["event_seq"]=double(++sequence_);fields["schema_version"]=1;
    stream_<<Json(std::move(fields)).Dump()<<'\n';
    if(!stream_)throw std::runtime_error("telemetry write failed");
}
} // namespace heteroloop
