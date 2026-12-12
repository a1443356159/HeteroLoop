#pragma once
#include "runtime/engine.h"
#include <atomic>
#include <functional>
#include <map>

namespace heteroloop {
using AgentTokens=std::vector<int32_t>;
enum class ToolType { Integer, String, Boolean };
struct ToolCall {
    std::string session,id,name;
    uint64_t turn=0;
    Json::Object arguments;
};
struct ToolSpec {
    std::map<std::string,ToolType> parameters; // required fields, no extra properties
    std::function<Json(const ToolCall &,const std::atomic_bool & cancelled)> execute;
    bool pure=false; // Explicit contract: depends only on validated arguments, no side effects.
    std::string description{};
};
class ToolRegistry {
public:
    void Add(std::string name,ToolSpec spec);
    const ToolSpec & Validate(const ToolCall &) const;
    std::string Grammar(bool allow_tool,bool allow_final) const;
    std::string Instructions() const;
private:
    std::map<std::string,ToolSpec> tools_;
};
struct AgentOptions {
    unsigned min_calls=0,max_calls=4,max_action_tokens=96,max_result_tokens=128;
    unsigned timeout_ms=30000;
    bool reuse_prefix=true;
    bool reuse_tool_results=true;
    unsigned prefill_batch=1;
    // An application with a known follow-up can request an exact reusable
    // prefix. The last sampled token is still an input for the next prefill.
    bool retain_for_next_turn=false;
};
struct AgentHooks {
    std::function<double()> now_ms;
    std::function<void()> observe;
    std::function<bool()> cancelled;
    // Reset the constrained decoder once per assistant action. Select only
    // from committed logits. Prefill/recovery never advance decoder state.
    std::function<void(const std::string & grammar)> begin_action;
    std::function<int32_t(const std::vector<float> &)> select;
    std::function<std::string(int32_t)> piece;
    std::function<AgentTokens(const ToolCall &,const Json &)> format_result;
    std::function<void(const AgentEvent &)> event;
    TelemetryEmitter * telemetry=nullptr;
};
struct AgentTurn {
    AgentTokens transcript; // includes the final sampled token, which may not have KV yet
    std::string answer;
    unsigned calls=0,reused=0,prefilled=0,result_tokens=0,generated=0,protected_predictions=0;
    unsigned cache_hits=0;
};
class AgentLoop {
public:
    AgentLoop(HeteroLoopRuntime &,std::string session,ToolRegistry,AgentHooks);
    AgentLoop(const AgentLoop &)=delete;
    AgentLoop & operator=(const AgentLoop &)=delete;
    // Full canonical prompt, including any retained conversational history.
    AgentTurn Run(const AgentTokens & prompt,const AgentOptions & options={});
    void Close();
private:
    HeteroLoopRuntime & runtime_;
    std::string session_;
    ToolRegistry tools_;
    AgentHooks hooks_;
    uint64_t turn_=0,revision_=0;
    AgentStage stage_=AgentStage::PLANNING;
    bool running_=false,closed_=false;
    double Now() const;
    void Event(AgentStage,AgentEventKind,const std::string & id={});
    void Observe();
    void Trace(const std::string &,Json::Object) const;
    void CheckHistory();
    StepOutput Step(int32_t,bool protect,bool retain=false);
    Json Execute(const ToolCall &,const ToolSpec &,unsigned timeout_ms);
};
} // namespace heteroloop
