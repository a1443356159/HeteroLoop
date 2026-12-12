#pragma once
#include "scheduler/kv_recovery_planner.h"
#include "telemetry/json.h"
#include <functional>

namespace heteroloop {
// One turn shares a single allowance across tool calls, channels and retries.
// Native work required to release a reader is accounted independently.
struct KvRecoveryBudget {
    unsigned rounds=0;
    double service_ms=0;
    bool Fits(unsigned n,double ms) const {return n<=rounds&&ms<=service_ms;}
    void Reserve(unsigned n,double ms);
    void Settle(double predicted_ms,double backend_ms);
};
struct KvConsumerPolicy {
    KvDependencies dependencies;
    unsigned recent=1,max_target_depth=kRounds;
    bool tool_wait_only=true;
    KvRecoveryBudget budget{32,100};
    double max_wait_ms=10;
    void Validate() const;
    Json ToJson() const;
    static KvConsumerPolicy Parse(const Json &);
};
// Only past observations are exposed to a selector. It has no authority over
// read safety, QoS, epochs, or the optional allowance.
struct KvConsumerSignals {
    unsigned end,depth;
    AgentStage stage;
    QoS qos;
    bool background;
    std::array<unsigned,kRounds> exact_prefix;
    Features previous;
    double future_probability,window_ms;
    KvRecoveryBudget remaining;
};
using KvTargetSelector=std::function<std::vector<KvTarget>(const KvConsumerSignals &)>;
std::vector<KvTarget> SelectKvTargets(const KvConsumerPolicy &,const KvConsumerSignals &,const KvTargetSelector &);
}
