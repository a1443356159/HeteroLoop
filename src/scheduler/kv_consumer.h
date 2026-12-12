#pragma once
#include "scheduler/kv_recovery_planner.h"
#include "telemetry/json.h"
#include <functional>
#include <deque>
#include <optional>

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
struct LookaheadPolicy {
    unsigned window=16,min_observations=2;
    double min_score=0.05;
    unsigned max_paired_rows=1;
    JointProjection projection=JointProjection::Compact;
    unsigned stride=1;
    double alpha=0;
};
struct KvConsumerPolicy {
    KvDependencies dependencies;
    unsigned recent=1,max_target_depth=kRounds;
    bool tool_wait_only=true;
    KvRecoveryBudget budget{32,100};
    double max_wait_ms=10;
    std::optional<LookaheadPolicy> lookahead;
    bool selected_history() const {return lookahead&&dependencies.mode==KvDependencyMode::Selected;}
    void Validate() const;
    Json ToJson() const;
    static KvConsumerPolicy Parse(const Json &);
};
// Ouro R3 layer 0, two complete 128-dimensional NeoX projections.
// These sketches are never visible through the KV read interface.
struct LookaheadHit {unsigned position;double score;unsigned observations;};
class KvLookahead {
public:
    void Observe(const LookaheadPolicy &,unsigned position,uint64_t epoch,uint64_t version,
                 const std::vector<float> & query,const std::vector<float> & key);
    std::optional<LookaheadHit> Predict(const LookaheadPolicy &,const Snapshot &,
                                        std::optional<LookaheadHit> * below_threshold=nullptr) const;
    std::vector<LookaheadHit> Rank(const LookaheadPolicy &,const Snapshot &) const;
private:
    struct Entry {unsigned position;uint64_t epoch,version;std::vector<float> key;};
    std::deque<Entry> keys_;
    std::vector<float> query_;
    unsigned observations_=0;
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
