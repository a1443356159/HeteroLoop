#include "agent/adapter.h"
#include <cmath>

namespace heteroloop {
EventDisposition AgentRuntimeAdapter::SubmitAgentEvent(const AgentEvent & e,double coordinator_ms) {
    if(e.session_id.empty())return EventDisposition::Stale;
    const Key key{e.session_id,e.turn_id,e.call_id,e.revision,e.kind};
    const auto old=seen_.find(key);
    if(old!=seen_.end())return old->second.stage==e.stage&&old->second.monotonic_us==e.monotonic_us&&
        old->second.predicted_window_us==e.predicted_window_us?EventDisposition::Duplicate:EventDisposition::Stale;
    // Keep duplicates idempotent even after the coordinator clock advances.
    // The event time has been truncated to whole microseconds by the driver.
    if(!std::isfinite(coordinator_ms)||coordinator_ms<0||e.monotonic_us<std::floor(coordinator_ms*1000))
        return EventDisposition::Stale;
    if(e.predicted_window_us&&(e.kind!=AgentEventKind::ToolIssued||
       e.predicted_window_us>std::numeric_limits<uint64_t>::max()-e.monotonic_us))return EventDisposition::Stale;
    if(e.session_id==session_&&(e.turn_id<turn_||(e.turn_id==turn_&&e.revision<=revision_)||e.monotonic_us<time_))return EventDisposition::Stale;
    if(active_&&e.session_id==session_&&e.turn_id==turn_&&e.kind==AgentEventKind::StartRequest)return EventDisposition::Stale;
    if(active_&&(e.session_id!=session_||e.turn_id<turn_||e.monotonic_us<time_||(e.turn_id==turn_&&e.revision<=revision_)))return EventDisposition::Stale;
    if((!active_||e.turn_id>turn_)&&e.kind!=AgentEventKind::StartRequest)return EventDisposition::Stale;
    // V1 tracks one outstanding tool and one deadline, with sequential calls
    // allowed in the same turn. StageChanged cannot forge or escape a wait.
    const bool waiting=active_&&stage_==AgentStage::TOOL_WAIT;
    if(e.kind!=AgentEventKind::Cancel&&e.kind!=AgentEventKind::Close){
        if((e.stage==AgentStage::TOOL_WAIT)!=(e.kind==AgentEventKind::ToolIssued)||
           waiting!=(e.kind==AgentEventKind::ToolReturned))return EventDisposition::Stale;
    }
    if(e.kind==AgentEventKind::ToolIssued&&(e.call_id.empty()||issued_.count(e.call_id)))return EventDisposition::Stale;
    if(e.kind==AgentEventKind::ToolReturned&&(e.stage!=AgentStage::RESULT_REASONING||
       !issued_.count(e.call_id)||returned_.count(e.call_id)))return EventDisposition::Stale;
    if(e.kind==AgentEventKind::StartRequest){issued_.clear();returned_.clear();PredictToolWindow(0);}
    if(e.kind==AgentEventKind::ToolIssued){
        issued_.insert(e.call_id);
        PredictToolWindow(e.predicted_window_us?e.monotonic_us+e.predicted_window_us:0);
    }
    if(e.kind==AgentEventKind::ToolReturned){
        returned_.insert(e.call_id);early_return_=predicted_return_&&e.monotonic_us<predicted_return_;
        predicted_return_=0;
    }
    seen_.emplace(key,e);session_=e.session_id;turn_=e.turn_id;revision_=e.revision;time_=e.monotonic_us;stage_=e.stage;
    active_=e.kind!=AgentEventKind::Close&&e.kind!=AgentEventKind::Cancel;
    if(!active_)PredictToolWindow(0);
    return EventDisposition::Accepted;
}
} // namespace heteroloop
