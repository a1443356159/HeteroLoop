#pragma once
#include "runtime/htp_owner.h"
#include <deque>

namespace heteroloop {
// A single CUDA session. The caller supplies a drained owner and a Full R4
// prefill. The only mutable KV history belongs to KvManager.
enum class LoopSchedule { Full, Shallow, Serial, Delayed4, Paired, Pack2, Pack3, Wide };
// A bounded view of the head of the pending queue. The live runtime lends
// checkpoint stamps from its existing pool, the fixed-depth runner from its
// FIFO. Neither path copies a hidden vector until a span has been admitted.
struct R2ReadySpan {
    unsigned begin=0,ready=0;
    using Lookup=std::function<std::optional<KvResumeBoundary>(unsigned)>;
    static R2ReadySpan Inspect(const Snapshot &,unsigned target_end,unsigned cap,const Lookup &);
    // Number of leading H3 checkpoints that prevent a subsequent H2 span
    // from joining AR. Only unblock when the whole gap and a real H2 row fit.
    static unsigned LeadingR3(const Snapshot &,unsigned target_end,unsigned rounds,const Lookup &);
    unsigned Width(unsigned limit,unsigned steps_left=0,bool coalesce=false) const;
};
struct LoopTiming {
    unsigned graphs=0,paired=0,repair_tokens=0,repair_batches=0;
    unsigned peak_pending=0;
    std::array<unsigned,kMaxWideRepairs+1> widths{};
    double graph_ms=0,backend_ms=0,readback_ms=0,workspace_ms=0;
};
class R2Pipeline {
public:
    R2Pipeline(KvManager &,HtpOwner &,PolicyConfig,LoopSchedule,unsigned width=0,
               JointProjection projection=JointProjection::Compact);
    StagedResult Prefill(const std::vector<int32_t> &);
    // steps_left includes this decode. Zero means the output horizon is unknown.
    StagedResult Advance(int32_t,unsigned steps_left=0);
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
    unsigned width_;
    JointProjection projection_;
    LoopTiming timing_;
    uint64_t id_=0;
    unsigned position_=0;
    uint64_t epoch_=0;
    GraphRequest Input(const std::vector<int32_t> &,unsigned depth,bool prefill=false);
    GraphRequest Resume(unsigned count,bool joint=false);
    void Record(const StagedResult &);
    void Publish(StagedResult &);
    void CatchUp(unsigned count);
};
} // namespace heteroloop
