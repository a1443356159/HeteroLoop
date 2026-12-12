#pragma once
#include "runtime/types.h"
#include <map>
#include <mutex>
#include <optional>

namespace heteroloop {
enum class LeaseState { Free, Live, Fenced };
struct MemoryLease { uint64_t id = 0, bytes = 0; };
class PhysicalMemoryLedger {
public:
    explicit PhysicalMemoryLedger(uint64_t available = 8*1024*MiB, uint64_t budget = 4*1024*MiB,uint64_t floor=1536*MiB);
    std::optional<MemoryLease> Reserve(const std::string & physical_id, uint64_t bytes);
    // Atomically replace completed/provisional reservations with actual allocations.
    // Failure leaves every old lease valid and charged.
    std::optional<std::vector<MemoryLease>> Reconcile(const std::vector<MemoryLease> &,
        const std::vector<std::pair<std::string,uint64_t>> & allocations);
    void Fence(MemoryLease);
    void Release(MemoryLease, bool device_complete);
    void SetAvailable(uint64_t bytes);
    // Live OS free memory already excludes resident allocations. Charge only
    // growth since the sample here, while retaining the startup budget above.
    void ObserveMemAvailable(uint64_t bytes);
    uint64_t reserved() const;
    uint64_t peak() const;
    uint64_t headroom() const; // Read-only estimate. Reserve still decides admission.
    bool urgent() const;
    static constexpr uint64_t safety_floor = 1536*MiB;
    static uint64_t KVBytes(unsigned context, unsigned kv_heads = 16, unsigned head_k = 128, unsigned head_v = 128);
private:
    struct Entry { uint64_t bytes; LeaseState state; std::string physical_id; };
    struct Physical {uint64_t bytes;unsigned references=0,fenced_references=0;};
    mutable std::mutex mutex_;
    uint64_t available_, budget_, floor_, next_ = 1, reserved_ = 0, peak_ = 0;
    std::optional<uint64_t> live_available_;
    uint64_t sampled_reserved_=0;
    bool Fits(uint64_t total) const; // mutex_ held
    std::map<uint64_t, Entry> entries_;
    std::map<std::string,Physical> physical_;
};
} // namespace heteroloop
