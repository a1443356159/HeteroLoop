#pragma once
#include "runtime/types.h"

namespace heteroloop {
// One exact KV target. Dense causal attention also requires the triangle of
// earlier positions and shallower rounds. Targets do not grant read access.
struct KvTarget { unsigned position, round; };
struct KvRepairSpan { unsigned begin,end,ready_depth,target_depth; };
struct KvRecoveryPlan {
    std::vector<KvRepairSpan> spans;
    unsigned requested_missing=0, closure_missing=0;
};
class KvRecoveryPlanner {
public:
    static KvRecoveryPlan Plan(const Snapshot &, const std::vector<KvTarget> &,unsigned max_span_len);
};
}
