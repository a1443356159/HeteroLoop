#pragma once
#include "runtime/kv_planes.h"
#include "runtime/memory_ledger.h"
#include "scheduler/barrier.h"
#include "runtime/recurrent_adapter.h"
#include <atomic>
#include <map>
#include <mutex>
#include <thread>

namespace heteroloop {
// Nonzero only for a successfully published graph whose target versions are uniform.
uint64_t PublishedRowVersion(const std::shared_ptr<KvTransaction> &);
enum class CommitStatus { Committed, Conflict, Cancelled, Invalid, StaleGeneration };
enum class KvTransactionState { Prepared, Committed, Cancelled, Rejected };
struct KvCommitReceipt { CommitStatus status=CommitStatus::Invalid;uint64_t commit_seq=0; };
struct KvManagerStats {
    uint64_t prepared=0, committed=0, conflicts=0, cancelled=0, rejected=0;
    uint64_t invalidated_computed=0,invalidated_copies=0,preserved_replay_slots=0;
    uint64_t snapshot_rows_reused=0,snapshot_rows_copied=0;
    uint64_t resident_reads=0,resident_misses=0;
    uint64_t native_prefill_tokens=0,native_decode_tokens=0,exported_tokens=0;
    uint64_t host_payload_bytes=0;
    size_t pending=0;
    bool closed=false;
};
struct KvReadView {
    BarrierDecision decision;
    std::optional<GraphRequest> request;
};
// Stamp stored alongside a hidden checkpoint, at the commit that produced it.
struct KvResumeBoundary {
    unsigned position=0, round=0;
    uint64_t version=0, prefix_epoch=0;
};
struct ModuleResume : KvResumeBoundary {std::vector<float> state;};

// Single authoritative KV publication boundary. Reads/preparation/cancellation are
// thread-safe; payload mutations and Commit are confined to the reference owner
// (the HtpOwner class name is retained for embedding compatibility).
class KvManager {
public:
    explicit KvManager(unsigned capacity=2048, unsigned words_per_layer=4,
        std::shared_ptr<PhysicalMemoryLedger> capture_ledger={}, size_t max_pending=64,ReferenceDomain domain=ReferenceDomain::HEXAGON,
        ModelLayout layout={},bool reuse_snapshot_rows=false,bool selected_history=false);
    bool SelectedHistory() const {return selected_history_;}
    void TrimSnapshotCache();
    bool HasNativeStorage() const {return bool(export_);}
    ModelLayout layout() const {return layout_;}
    // A missing dependency returns no ticket. Only the original committed input
    // may be replayed. A continuation must still own its unpublished ticket.
    std::optional<GraphRequest> PrepareModule(GraphRequest,ModuleTask,const TokenExitPolicy & guard={},
        const StagedResult * previous=nullptr,std::optional<ModuleResume> resume={});
    std::vector<uint16_t> ReadFixed(unsigned position,bool output) const;
    ReferenceDomain reference_domain() const {return reference_domain_;}
    void BindWriter(std::thread::id);
    Snapshot AcquireSnapshot() const;
    SpanKVVersion SpanVersion(unsigned begin,unsigned end,unsigned target=4) const;
    BarrierDecision CheckRead(const ReadContract &,const PolicyConfig & = {},double blocked_ms=0,double hard_ms=1000) const;
    // Barrier evaluation and snapshot capture use the same lock and metadata version.
    KvReadView AcquireRead(GraphRequest,const ReadContract &,const PolicyConfig & = {},bool prefer_resident=false);
    // Atomically validate a fenced, unpublished token result and extend its
    // transaction. Earlier slices remain private; final Commit publishes all
    // rounds once. A changed dependency blocks extension and requires replay.
    KvReadView ContinueToken(GraphRequest,const StagedResult &,const ReadContract &,const PolicyConfig &,uint64_t generation,bool prefer_resident=false);
    GraphRequest Prepare(GraphRequest,bool prefer_resident=false);
    GraphRequest PrepareRecovery(GraphRequest,const std::vector<KvResumeBoundary> &,bool prefer_resident=false);
    CommitStatus Commit(const StagedResult &,uint64_t device_generation);
    // The original terminal outcome, including this transaction's exact commit
    // sequence; published_seq() may already include a later asynchronous commit.
    std::optional<KvCommitReceipt> Receipt(const GraphRequest &) const;
    // Linearizes against Commit. Cancellation does not release any caller's
    // snapshot/device lease; the worker must still drain/fence before destruction.
    bool Cancel(const GraphRequest &);
    size_t CancelJob(uint64_t job_id);
    void Close();
    bool IsCancelled(const GraphRequest &) const;
    KvManagerStats Stats() const;
    bool Materialize(unsigned begin,unsigned end,unsigned target);
    // Owner only. Populate holes left by a source upgrade, never replace
    // computed rows or grant read permission. Returns copies, or nullopt.
    std::optional<unsigned> FillMissing(unsigned end,unsigned depth,uint64_t epoch);
    // Non-publishable diagnostic ticket. Never grants a calibrated decode.
    std::optional<GraphRequest> PreparePreview(GraphRequest,uint64_t epoch);
    void InvalidatePrefix(unsigned from);
    // Owner only. Keep an identical, native prefix. Reserve one input for
    // recomputing the next logits when the requested prompt matches in full.
    unsigned RetainPrompt(const std::vector<int32_t> & prompt,bool reuse);
    uint64_t published_seq() const { return published_.load(std::memory_order_acquire); }
    std::vector<uint16_t> ReadSlice(unsigned pos,unsigned round) const;
    uint64_t payload_bytes() const { return planes_.bytes(); }
    // Transitional source compatibility; runtime callers use the APIs above.
    GraphRequest Freeze(GraphRequest request) {
        std::lock_guard<std::mutex> lock(mutex_);return PrepareLocked(std::move(request));
    }
    CommitStatus CommitRecovery(const StagedResult & r,uint64_t generation) { return Commit(r,generation); }
private:
    friend class HtpOwner;
    void BindNativeStorage(NativeKvExport,NativeKvTail);
    bool BeginPrimary(const GraphRequest &);
    void ConfirmAppend(const GraphRequest &);
    void ExportLocked(unsigned begin,unsigned end);
    NativeKvExport export_;
    NativeKvTail complete_tail_;
    std::weak_ptr<KvTransaction> fenced_append_;
    std::vector<uint64_t> device_versions_;
    bool ResolvePrimary(GraphRequest &,const std::vector<uint8_t> & resident);
    GraphRequest PrepareLocked(GraphRequest,bool token_extension=false,bool prefer_resident=false);
    GraphRequest IssueLocked(GraphRequest);
    CommitStatus CommitModule(const StagedResult &);
    CommitStatus ValidatePreparedLocked(const StagedResult &,uint64_t) const;
    void CheckWriter() const;
    void RecomputeFrontiers();
    void CaptureRows(GraphRequest &,const std::vector<uint8_t> & resident={});
    void PruneTransactions();
    bool CancelLocked(const std::shared_ptr<KvTransaction> &);
    CommitStatus CommitPayload(const StagedResult &,uint64_t generation,bool publish=true);
    CommitStatus CommitSelected(const StagedResult &);
    mutable std::mutex mutex_;
    std::thread::id writer_{};
    Snapshot state_;
    const ModelLayout layout_;
    const bool selected_history_;
    std::vector<std::optional<int32_t>> committed_inputs_;
    ContiguousKVPlaneManager planes_;
    std::atomic<uint64_t> published_{0};
    std::shared_ptr<PhysicalMemoryLedger> capture_ledger_;
    struct CachedRow {uint64_t version=0;std::shared_ptr<const KVSlice> slice;};
    std::vector<std::array<CachedRow,kRounds>> cached_rows_;
    const std::shared_ptr<const int> identity_=std::make_shared<const int>(0);
    std::map<uint64_t,std::weak_ptr<KvTransaction>> transactions_;
    size_t max_pending_;
    const ReferenceDomain reference_domain_;
    uint64_t next_transaction_=0;
    KvManagerStats stats_;
};
} // namespace heteroloop
