#pragma once
#include "runtime/types.h"
#include <optional>

namespace heteroloop {
// The predictor sees only committed history and the most recent resource sample.
struct ChunkSignals {
    unsigned position=0;
    AgentStage stage=AgentStage::PLANNING;
    Features previous;
    std::array<unsigned,kRounds> exact_prefix{};
    ModelLayout layout;
    unsigned full_output_prefix=0;
    QoS qos=QoS::GREEN;
    bool evidence_known=false;
    double rho_htp=1;
};
struct ChunkForecast {
    double future_demand_probability=1; // probability of a subsequent native full-depth read
    double predicted_tool_window_ms=0;
    std::optional<std::array<double,kRounds>> exit_risk;
    void Validate() const;
};
struct ChunkCost {
    unsigned mandatory_rounds=0,future_rounds=0,replay_rounds=0;
    unsigned primary_batches=0,secondary_batches=0;
    double decode_ms=0,mandatory_ms=0,future_ms=0,masked_ms=0,risk_ms=0;
    double expected_stall_ms=0,score_ms=0;
    bool depth_profiled=false;
    const char * window_reason="no_future_work";
};
struct ChunkEstimate {
    ChunkForecast forecast;
    std::array<ChunkCost,kRounds> costs{};
    unsigned closure_rounds=0;
    double budget_ms=0,inflation=1;
};
} // namespace heteroloop
