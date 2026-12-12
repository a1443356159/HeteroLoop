#pragma once
#include "runtime/types.h"
#include "runtime/policy.h"
#include "scheduler/chunk_cost.h"

namespace heteroloop {
struct RouterInput {
    unsigned position=0;
    AgentStage stage=AgentStage::PLANNING;
    Features features;
    QoS qos=QoS::GREEN;
    double pending_debt=0,overlap=0,future_demand_probability=1;
    std::array<double,4> decode_ms{17.17,35.45,53.0,70.81};
    std::array<double,4> exit_risk{1,0.4,0.1,0};
    double repair_round_ms=17.17,risk_lambda=10;
    bool allow_r1_exit=false;
    bool protect_output=false; // Current structured field, independent of historical features.
    bool has_cost_estimate=false; // Legacy explicit estimate, mutually exclusive with joint scheduling.
    unsigned steps_to_strict=0; // Including this input. Zero if no exact horizon is known.
};
struct ExitDecision {unsigned target_out_depth=4,target_kv_depth=4;bool chunk_lock=false;bool decode_allowed=true;};
bool GuardAllowsShallow(const Features &,unsigned position,const PolicyConfig &);
class DebtAwareChunkRouter {
public:
    static constexpr unsigned W_chunk=16;
    explicit DebtAwareChunkRouter(PolicyConfig p={}):policy_(std::move(p)){policy_.Validate();}
    double Cost(unsigned depth,const RouterInput &) const;
    ExitDecision Decide(const RouterInput &);
private:
    PolicyConfig policy_;
    unsigned depth_=4,calm_=0,risky_=0,last_position_=0,lock_until_=0;
    AgentStage stage_=AgentStage::PLANNING;bool started_=false;
};
// A copy is previewed before execution. Publish the copy only after token commit.
class GuardedChunkRouter {
public:
    bool AtBoundary(const RouterInput &,const PolicyConfig &) const;
    unsigned Plan(const RouterInput &,unsigned minimum,const PolicyConfig &,const ChunkEstimate * joint=nullptr,unsigned maximum=kRounds);
    const std::optional<ChunkForecast> & forecast() const {return forecast_;}
    void Observe(unsigned actual_depth,bool confident,const PolicyConfig &);
    unsigned begin() const {return begin_;}
    unsigned eligible_floor() const {return floor_;}
private:
    bool started_=false;
    std::optional<ChunkForecast> forecast_;
    unsigned begin_=0,next_=0,depth_=4,calm_=0,lock_=0,floor_=4;
    AgentStage stage_=AgentStage::PLANNING;
};
} // namespace heteroloop
