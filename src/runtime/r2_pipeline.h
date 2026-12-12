#pragma once
#include "runtime/htp_owner.h"
#include <deque>

namespace heteroloop {
// A single CUDA session. The caller supplies a drained owner and a Full R4
// prefill. The only mutable KV history belongs to KvManager.
enum class LoopSchedule { Full, Shallow, Serial, Delayed4, Paired };
struct LoopTiming {
    unsigned graphs=0,paired=0,repair_tokens=0,repair_batches=0;
    double graph_ms=0,backend_ms=0,readback_ms=0,workspace_ms=0;
};
class R2Pipeline {
public:
    R2Pipeline(KvManager &,HtpOwner &,PolicyConfig,LoopSchedule);
    StagedResult Prefill(const std::vector<int32_t> &);
    StagedResult Advance(int32_t);
    void Drain();
    // Unpublished full-depth read of a repaired history.
    std::vector<float> Probe(int32_t);
    const LoopTiming & timing() const {return timing_;}
    unsigned pending() const {return unsigned(queue_.size());}
private:
    struct Saved {KvResumeBoundary boundary;std::vector<float> hidden;};
    std::deque<Saved> queue_;
    KvManager & kv_;HtpOwner & owner_;
    PolicyConfig policy_;LoopSchedule mode_;
    LoopTiming timing_;
    uint64_t id_=0;
    unsigned position_=0;
    uint64_t epoch_=0;
    GraphRequest Input(const std::vector<int32_t> &,unsigned depth,bool prefill=false);
    GraphRequest Resume(unsigned count);
    void Record(const StagedResult &);
    void Publish(StagedResult &);
    void CatchUp(unsigned count);
};
} // namespace heteroloop
