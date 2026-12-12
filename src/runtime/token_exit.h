#pragma once
#include "runtime/types.h"
#include <optional>

namespace heteroloop {
// Explicit experimental output-risk thresholds. This never qualifies approximate
// KV or claims held-out quality calibration. Missing required signals fail closed.
struct TokenExitPolicy {
    bool enabled=false;
    unsigned min_depth=2;
    std::string signals="gate_and_logits";
    double max_entropy=3,min_margin=0.15,min_exit_prob=0.8;
    std::optional<double> max_hidden_delta,max_far_attention;
    std::string history_repair="incremental"; // continue_full and restart_full are ablations
    bool chunk_router=false;
    unsigned tool_call_kv_depth=4,final_response_kv_depth=4;
    bool joint_scheduling=false;
    double predicted_tool_window_ms=0; // pre-issue hint, independent of the actual tool duration
    void Validate() const;
    Json ToJson() const;
    static TokenExitPolicy Load(const std::string &);
};
struct TokenExitDecision {bool exit=false;std::string reason;};
// Unlike the exit decision, reaching R4 alone is not evidence for lowering a future default.
TokenExitDecision CheckTokenConfidence(const TokenExitPolicy &,const Features &,unsigned position,unsigned depth);
TokenExitDecision EvaluateTokenExit(const TokenExitPolicy &,const Features &,unsigned position,unsigned depth);
}
