#include "agent/adapter.h"

namespace heteroloop {
EventDisposition AgentRuntimeAdapter::SubmitAgentEvent(const AgentEvent & e) {
    if(e.session_id.empty())return EventDisposition::Stale;
    const Key key{e.session_id,e.turn_id,e.call_id,e.revision,e.kind};
    const auto old=seen_.find(key);
    if(old!=seen_.end())return old->second.stage==e.stage&&old->second.monotonic_us==e.monotonic_us?EventDisposition::Duplicate:EventDisposition::Stale;
    if(e.session_id==session_&&(e.turn_id<turn_||(e.turn_id==turn_&&e.revision<=revision_)||e.monotonic_us<time_))return EventDisposition::Stale;
    if(active_&&e.session_id==session_&&e.turn_id==turn_&&e.kind==AgentEventKind::StartRequest)return EventDisposition::Stale;
    if(active_&&(e.session_id!=session_||e.turn_id<turn_||e.monotonic_us<time_||(e.turn_id==turn_&&e.revision<=revision_)))return EventDisposition::Stale;
    if((!active_||e.turn_id>turn_)&&e.kind!=AgentEventKind::StartRequest)return EventDisposition::Stale;
    if(e.kind==AgentEventKind::ToolIssued&&(e.call_id.empty()||issued_.count(e.call_id)))return EventDisposition::Stale;
    if(e.kind==AgentEventKind::ToolReturned&&(!issued_.count(e.call_id)||returned_.count(e.call_id)))return EventDisposition::Stale;
    if(e.kind==AgentEventKind::StartRequest){issued_.clear();returned_.clear();early_return_=false;}
    if(e.kind==AgentEventKind::ToolIssued)issued_.insert(e.call_id);
    if(e.kind==AgentEventKind::ToolReturned){returned_.insert(e.call_id);early_return_=predicted_return_&&e.monotonic_us<predicted_return_;}
    seen_.emplace(key,e);session_=e.session_id;turn_=e.turn_id;revision_=e.revision;time_=e.monotonic_us;stage_=e.stage;
    active_=e.kind!=AgentEventKind::Close&&e.kind!=AgentEventKind::Cancel;
    return EventDisposition::Accepted;
}
} // namespace heteroloop
