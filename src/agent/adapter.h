#pragma once
#include "runtime/types.h"
#include <map>
#include <set>
#include <tuple>

namespace heteroloop {
enum class AgentEventKind { StartRequest, StageChanged, ToolIssued, ToolReturned, Cancel, Close };
enum class EventDisposition { Accepted, Duplicate, Stale };
struct AgentEvent {
    std::string session_id,call_id;
    uint64_t turn_id=0,revision=0,monotonic_us=0;
    AgentStage stage=AgentStage::PLANNING;
    AgentEventKind kind=AgentEventKind::StartRequest;
};
class AgentRuntimeAdapter {
public:
    EventDisposition SubmitAgentEvent(const AgentEvent &);
    AgentStage stage() const {return stage_;}
    bool early_tool_return() const {return early_return_;}
    void PredictToolWindow(uint64_t deadline_us){predicted_return_=deadline_us;early_return_=false;}
private:
    std::string session_;uint64_t turn_=0,revision_=0,time_=0,predicted_return_=0;
    AgentStage stage_=AgentStage::PLANNING;
    bool active_=false,early_return_=false;
    using Key=std::tuple<std::string,uint64_t,std::string,uint64_t,AgentEventKind>;
    std::map<Key,AgentEvent> seen_;
    std::set<std::string> issued_,returned_;
};
} // namespace heteroloop
