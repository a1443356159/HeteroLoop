#pragma once
#include "runtime/types.h"

namespace heteroloop {
// A write goal, never permission to read. The default requires native closure.
struct KvTarget { unsigned position, round; };
enum class KvDependencyMode { Full, Selected, Window };
struct KvDependencies {
    KvDependencyMode mode=KvDependencyMode::Full;
    // Number of preceding positions, excluding the target, per logical round.
    std::array<unsigned,kRounds> lookback{};
    static KvDependencies Selected(){return {KvDependencyMode::Selected,{}};}
    static KvDependencies Window(std::array<unsigned,kRounds> w){return {KvDependencyMode::Window,w};}
    bool truncated() const {return mode!=KvDependencyMode::Full;}
    const char * name() const {
        return !truncated()?"full":mode==KvDependencyMode::Selected?"selected":"window";
    }
};
struct KvRepairSpan { unsigned begin,end,ready_depth,target_depth; };
struct KvRecoveryPlan {
    std::vector<KvRepairSpan> spans;
    // Logical missing rounds, excluding replay and any subsequent invalidations.
    unsigned requested_missing=0, closure_missing=0, full_missing=0;
};
class KvRecoveryPlanner {
public:
    static KvRecoveryPlan Plan(const Snapshot &, const std::vector<KvTarget> &,unsigned max_span_len,KvDependencies={});
};
}
