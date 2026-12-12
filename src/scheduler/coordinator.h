#pragma once
#include "scheduler/router.h"
#include "scheduler/debt.h"
#include "scheduler/barrier.h"
#include "scheduler/qos.h"
#include "scheduler/kv_consumer.h"
#include "runtime/profile.h"
#include "agent/adapter.h"

namespace heteroloop {
enum class Affinity { GPU_BACKFILL, HTP_REPAIR, DEFER_HOLD, DROP_TO_REUSE };
// A read can be urgent while resource pressure is GREEN, RED or a hard stop.
enum class RecoveryNeed { Optional, ToolDeadline, BlockedRead };
struct Admission {
    Affinity action=Affinity::DEFER_HOLD;
    unsigned batch=1;
    double utility=0,predicted_ms=0;
    uint64_t kv_bytes=0,snapshot_bytes=0,staging_bytes=0;
    const char * reason="no_candidate";
    unsigned memory_rejections=0,occupancy_rejections=0,traffic_rejections=0,deadline_rejections=0;
    unsigned budget_rejections=0;
};
struct AdmissionContext {
    QoS qos=QoS::GREEN;bool strict=false,tool_wait=false,deep_demand=true,htp_busy=false,idle=true,allow_b8=false;
    bool calibrated_strict=false;
    unsigned context_length=512;
    double now_ms=0,remaining_window_ms=0;
    RecoveryNeed need=RecoveryNeed::Optional;
    std::optional<unsigned> resumable_tokens; // otherwise estimate from job metadata
    uint64_t headroom_bytes=std::numeric_limits<uint64_t>::max();
    unsigned words_per_layer=4096;
    bool capture_snapshot=false,secondary_available=true,probe_known=false;
    double rho_htp=1;
    std::optional<KvRecoveryBudget> allowance;
    bool joint_cuda=false; // primary AR graph with an independent causal R3/4 span
    JointProjection joint_projection=JointProjection::Compact;
    bool selected_cuda=false;
};
struct ChunkContext {
    AdmissionContext resources;
    AgentStage stage=AgentStage::PLANNING;
    ChunkForecast forecast;
    std::vector<unsigned> resume_depth; // zero where the checkpoint is absent or no longer valid
    size_t free_checkpoints=0;
    bool recovery_busy=false,full_history_on_gap=false;
    bool sparse_selection=false;
    double optional_delay_ms=0,secondary_delay_ms=0;
};
class Coordinator {
public:
    explicit Coordinator(Profile p,FeatureFlags f={}):Coordinator(std::move(p),FromFlags(f)){legacy_batch_override_=true;}
    Coordinator(Profile p,PolicyConfig c,bool secondary_reference=false):debt(c),barrier(c),qos(c),profile_(std::move(p)),flags_(c.Flags()),policy_(c),router_(c),last_epoch_(-c.epoch_ms),secondary_reference_(secondary_reference){c.Validate();}
    ExitDecision PlanStep(const RouterInput &,bool commit=true);
    void RestartPrompt(){router_=DebtAwareChunkRouter(policy_);debt=SpanDebtQueue(policy_);}
    Admission PlanRecovery(const RecoveryJob &,const AdmissionContext &) const;
    ChunkEstimate EstimateChunk(const Snapshot &,const ChunkContext &) const;
    bool EpochDue(double now_ms,bool event);
    SpanDebtQueue debt;
    AgentRuntimeAdapter agent;
    DemandDrivenCausalBarrier barrier;
    QoSMonitor qos;
    const FeatureFlags & flags() const {return flags_;}
private:
    static PolicyConfig FromFlags(FeatureFlags f){PolicyConfig p;p.SetFlags(f);return p;}
    Profile profile_;FeatureFlags flags_;PolicyConfig policy_;DebtAwareChunkRouter router_;double last_epoch_;bool legacy_batch_override_=false,secondary_reference_=false;
};
} // namespace heteroloop
