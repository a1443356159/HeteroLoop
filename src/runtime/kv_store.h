#pragma once
#include "runtime/types.h"
#include <atomic>
#include <mutex>
#include <thread>
#include "runtime/memory_ledger.h"

namespace heteroloop {
class PagedExpansion {
public:
    static constexpr unsigned page_tokens = 256;
    virtual ~PagedExpansion() = default;
    virtual bool ReserveContiguousWindow(unsigned round, unsigned first_page, unsigned page_count) = 0;
};
class ContiguousKVPlaneManager {
public:
    // Actual model width is n_kv_heads*(dim_k+dim_v)=4096 half words per layer.
    explicit ContiguousKVPlaneManager(unsigned capacity = 2048, unsigned words_per_layer = 4096);
    void Write(const KVSlice & slice);
    std::vector<uint16_t> Read(unsigned position, unsigned round) const;
    void Materialize(unsigned position, unsigned source, unsigned target);
    uint64_t bytes() const;
    unsigned words_per_token() const { return width_ * kPhysicalLayers; }
    unsigned capacity() const { return capacity_; }
private:
    unsigned capacity_, width_;
    // Each layer/round plane is contiguous; no sparse metadata enters attention kernels.
    std::array<std::vector<uint16_t>, kRounds * kPhysicalLayers> planes_;
};
enum class CommitStatus { Committed, Conflict, Cancelled, Invalid, StaleGeneration };
class KvStore {
public:
    explicit KvStore(unsigned capacity = 2048, unsigned words_per_layer = 4,std::shared_ptr<PhysicalMemoryLedger> capture_ledger={});
    void BindWriter(std::thread::id id);
    Snapshot AcquireSnapshot() const;
    SpanKVVersion SpanVersion(unsigned begin,unsigned end,unsigned target=4) const;
    GraphRequest Freeze(GraphRequest request) const;
    CommitStatus CommitRecovery(const StagedResult &, uint64_t device_generation);
    bool Materialize(unsigned begin, unsigned end, unsigned target);
    void InvalidatePrefix(unsigned from);
    uint64_t published_seq() const { return published_.load(std::memory_order_acquire); }
    std::vector<uint16_t> ReadSlice(unsigned pos, unsigned round) const;
    uint64_t payload_bytes() const { return planes_.bytes(); }
private:
    void CheckWriter() const;
    void RecomputeFrontiers();
    mutable std::mutex mutex_;
    std::thread::id writer_{};
    Snapshot state_;
    ContiguousKVPlaneManager planes_;
    std::atomic<uint64_t> published_{0};
    std::shared_ptr<PhysicalMemoryLedger> capture_ledger_;
};
} // namespace heteroloop
