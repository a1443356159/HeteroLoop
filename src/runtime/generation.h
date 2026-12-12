#pragma once
#include "runtime/engine.h"
#include <functional>

namespace heteroloop {
struct GenerationHooks {
    std::function<double()> now_ms;
    std::function<void()> observe;
    std::function<void(double)> tool_wait;
    std::function<bool(int32_t)> is_eog;
    std::function<void(int32_t,unsigned)> output;
    std::function<void(const AgentEvent &)> event;
    unsigned tool_call_tokens=0;
    std::function<void(int32_t,unsigned)> tool_call_output;
    std::function<bool(AgentStage,unsigned)> protect_output;
};
struct GenerationResult {
    std::vector<int32_t> tokens;
    std::string stop_reason="max_new_tokens";
    unsigned tool_prefill_tokens=0;
    std::vector<int32_t> tool_call;
};
// Greedy autoregression with caller-provided tool text; no external tool execution.
GenerationResult Generate(HeteroLoopRuntime &,const std::vector<int32_t> & prompt,
    const std::vector<int32_t> & tool_result,unsigned max_new_tokens,double tool_window_ms,
    const GenerationHooks &);
std::string Utf8Display(const std::string & bytes); // exact bytes remain separately exportable
}
