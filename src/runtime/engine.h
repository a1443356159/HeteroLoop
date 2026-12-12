#pragma once
#include "runtime/adreno_worker.h"
#include "runtime/session.h"
#include "scheduler/coordinator.h"
#include "scheduler/kv_recovery_planner.h"
#include <chrono>
#include <optional>
#include "telemetry/emitter.h"

namespace heteroloop {
struct RecoveryWork {
    uint64_t foreground=0,committed_foreground=0,catchup=0,background_primary=0,background_secondary=0;
    uint64_t replay=0,discarded_repair=0,paused=0,resumed=0;
    uint64_t evicted_checkpoints=0,stale_checkpoints=0;
    uint64_t fallback_copies=0,truncated_rounds=0,approximate_targets=0;
    uint64_t optional_reserved=0,budget_holds=0,strict_rounds=0;
    double optional_predicted_ms=0,optional_backend_ms=0,optional_wait_ms=0,strict_wait_ms=0;
    uint64_t prelude_calls=0,coda_calls=0,head_calls=0;
};
struct RuntimeConfig {
    unsigned capacity=2048,words_per_layer=4; // Device adapter sets 4096; host uses reduced deterministic planes.
    size_t hidden_pool_bytes=64*MiB;
    uint64_t mem_available=8*1024*MiB;
    bool allow_b8=false;
    FeatureFlags flags;
    PolicyConfig policy;
    TelemetryEmitter * telemetry=nullptr; // caller retains lifetime; full effective policy emitted at construction
    std::shared_ptr<PhysicalMemoryLedger> physical_memory;
    bool capture_device_snapshots=false;
    bool reuse_snapshot_rows=false;
    TokenExitPolicy token_exit;
    std::function<void(const StagedResult &,unsigned)> observe_decode; // final result, first attempted depth
    // Pure preview. Can be called again at the same boundary after a blocked step.
    std::function<ChunkForecast(const ChunkSignals &)> forecast_chunk;
    std::optional<KvConsumerPolicy> consumer;
    KvTargetSelector select_history;
};
// Bind a sparse repair decision to this manager and this consumer position.
// A request cannot authorize approximate history or replace the read barrier.
struct KvConsumerDemand {
    explicit KvConsumerDemand(const Snapshot & s,std::vector<KvTarget> t,KvDependencies d={})
        :owner(s.owner),epoch(s.prefix_epoch),end(s.length),targets(std::move(t)),dependencies(d){}
    std::shared_ptr<const int> owner;
    uint64_t epoch;
    unsigned end;
    std::vector<KvTarget> targets;
    KvDependencies dependencies;
};
// Coordinator calls are confined to the creating thread. There are exactly two device worker threads.
class HeteroLoopRuntime {
public:
    HeteroLoopRuntime(Profile,std::unique_ptr<ExecutionBackend> htp,std::unique_ptr<ExecutionBackend> gpu,RuntimeConfig={});
    ~HeteroLoopRuntime();
    EventDisposition SubmitAgentEvent(const AgentEvent &,bool defer_tool_tick=false);
    unsigned AlignPrompt(const std::string & session,const std::vector<int32_t> & prompt,bool reuse);
    StepOutput AdvanceStep(int32_t token,RouterInput input,const KvConsumerDemand * demand=nullptr);
    // One atomic Full R4 append for known inputs. Never invokes a sampler or tool.
    StepOutput Prefill(const std::vector<int32_t> & inputs);
    unsigned PrefillWidth(unsigned remaining,unsigned limit) const;
    // Diagnostic R4 read of the current canonical prefix. Runs the real owner
    // and admission path but cancels its ticket: no token/KV/Agent publication.
    StagedResult ProbeReference(int32_t token);
    // Explicit mixed-history consumer for validation. Never commits or samples.
    // PrepareFallbacks can populate missing rows, but cannot relax a reader.
    bool PrepareFallbacks(unsigned end,unsigned depth,uint64_t prefix_epoch);
    StagedResult PreviewMixed(int32_t token,uint64_t prefix_epoch);
    BarrierDecision EnsureRead(const ReadContract &,double blocked_ms,double hard_deadline_ms=1000);
    // Full requires native closure. Selected/Window require actual computation
    // at the requested positions, which alone does not authorize Strict reads.
    bool EnsureTargets(const std::vector<KvTarget> &,uint64_t prefix_epoch,KvDependencies={});
    // Replace the unsent target set. Tick replans after each fenced
    // batch. Acceptance only queues the work, EnsureRead still gates readers.
    bool QueueTargets(std::vector<KvTarget>,uint64_t prefix_epoch,KvDependencies={});
    RecoveryWork FinishMeasurements();
    void ObserveResources(const ResourceSample &);
    // Collector admission gate: closing stops new foreground/repair work;
    // already submitted graphs are drained at their normal device boundary.
    void SetDeviceAdmission(bool open){
        CheckCoordinator();device_admission_open_=open;
        if(!open&&gate_)gate_->revoked->store(true);
    }
    void Tick(double now_ms,bool event=false);
    void Cancel();
    bool ResetBackend();
    Snapshot snapshot() const {return kv_->AcquireSnapshot();}
    uint64_t reserved_bytes() const {return memory_->reserved();}
    unsigned pending_debt() const;
    unsigned recovery_depth() const;
    unsigned max_depth() const {return profile_.layout().loops;}
    // For tool drivers. nullopt preserves legacy timing, zero means unknown.
    std::optional<uint64_t> joint_tool_window_us() const;
    size_t checkpoint_count() const {CheckCoordinator();return checkpoints_.size();}
    size_t committed_steps() const {return session_->committed_steps();}
    QoS qos() const {return coordinator_.qos.tier();}
    const char * qos_reason() const {return coordinator_.qos.reason();}
    const PolicyConfig & policy() const {return config_.policy;}
    bool selected_history() const {return config_.consumer&&config_.consumer->selected_history();}
    Features LatestFeatures() const;
    unsigned capacity() const {return config_.capacity;}
    KvRecoveryBudget remaining_budget() const {CheckCoordinator();return remaining_;}
private:
    struct Checkpoint {HiddenLease lease;unsigned depth;size_t words;uint64_t version,epoch;};
    struct Pending {
        uint64_t job;unsigned end;MemoryLease memory;std::future<GpuCompletion> future;
        bool explicit_targets=false;
        unsigned begin=0,depth=0;
    };
    struct HtpPending {
        uint64_t job;unsigned begin,end;std::future<StagedResult> staged;
        std::optional<std::future<CommitStatus>> committed;
        unsigned executed_rounds=0;
        GraphRequest boundary;
        std::vector<float> hidden;
        bool explicit_targets=false;
        MemoryLease memory;
    };
    void CheckCoordinator() const;
    static RuntimeConfig Normalize(RuntimeConfig);
    void PollCompletion(bool wait=false);
    void FinishRecoveryGate();
    void ReconcileDebt();
    unsigned ResumeDepth(const Snapshot &,unsigned position) const;
    AdmissionContext ResourceContext(double now,unsigned length) const;
    std::vector<KvTarget> ConsumerTargets(const Snapshot &,unsigned depth,bool background,double probability) const;
    void ReserveOptional(unsigned rounds,double ms,const char * lane);
    void SettleOptional(double predicted,const StagedResult &);
    StagedResult LaunchLookahead(const GraphRequest &,unsigned steps_to_strict);
    StagedResult LaunchSelected(const GraphRequest &);
    ChunkEstimate EstimateChunk(const Snapshot &,const RouterInput &) const;
    void TraceChunk(const ChunkEstimate &,const RouterInput &,unsigned first,unsigned actual) const;
    void TrimCheckpoints(bool all);
    StagedResult Probe(int32_t token,std::optional<uint64_t> mixed_epoch);
    unsigned StrictWidth(unsigned begin,unsigned end,unsigned ready,unsigned target) const;
    bool Repair(unsigned position,unsigned target,KvDependencies={},
                std::chrono::steady_clock::time_point wait_started={},unsigned width=1);
    bool AcceptRepair(const GraphRequest &,const std::vector<float> &,KvDependencies,bool & exact);
    bool EnsureOutputs(unsigned end,uint64_t epoch);
    std::optional<GraphRequest> PrepareModuleRepair(unsigned position,unsigned target,bool full,bool secondary=false);
    bool RepairModule(unsigned position,unsigned target,bool full);
    bool Promote(const GraphRequest &,const std::vector<float> &);
    void RecordRepair(const GraphRequest &,bool secondary,bool synchronous,bool committed);
    GraphRequest RecoveryRequest(unsigned begin,unsigned end);
    GraphRequest RepairRequest(unsigned begin,unsigned end,unsigned target=kRounds);
    GraphRequest PrepareRequest(GraphRequest,bool primary=false);
    Profile profile_;RuntimeConfig config_;std::thread::id coordinator_thread_;
    std::shared_ptr<PhysicalMemoryLedger> memory_;
    std::vector<MemoryLease> resident_;
    std::unique_ptr<KvManager> kv_;
    std::unique_ptr<HiddenStatePool> pool_;
    std::unique_ptr<HtpOwner> htp_;
    std::unique_ptr<AdrenoWorker> gpu_;
    std::unique_ptr<InferenceSession> session_;
    Coordinator coordinator_;
    GuardedChunkRouter chunk_;
    RecoveryWork work_;
    KvRecoveryBudget remaining_;
    KvLookahead lookahead_;
    bool optional_exhausted_=false;
    std::map<unsigned,Checkpoint> checkpoints_;
    std::vector<int32_t> tokens_;
    std::vector<KvTarget> queued_targets_;
    KvDependencies queued_dependencies_;
    // Only this read can authorize urgent recovery. Caller hints survive it.
    struct WaitingRead {ReadContract contract;double expires_ms;};
    std::optional<WaitingRead> waiting_read_;
    std::optional<Pending> pending_;
    std::optional<HtpPending> htp_pending_;
    // Exactly one speculative batch can be in flight across both lanes.
    struct RecoveryGate {
        std::shared_ptr<std::atomic_bool> revoked;
        Admission plan;
        bool blocked_read;
        double inflation;
        KvDependencies dependencies;
    };
    std::optional<RecoveryGate> gate_;
    std::optional<std::chrono::steady_clock::time_point> pressure_since_;
    std::optional<Features> latest_features_;
    uint64_t features_epoch_=0;
    std::string session_id_="default";
    bool device_admission_open_=true;
    bool cancelled_=false,last_idle_=false,future_deep_=false;
    double now_=0,next_gpu_ms_=0,next_optional_ms_=0,rho_htp_=1;
    uint64_t next_job_=1000;
};
} // namespace heteroloop
