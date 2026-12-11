#pragma once
#include "runtime/memory_ledger.h"
#include <memory>

namespace heteroloop {
struct HiddenLease { unsigned slot = 0; uint64_t generation = 0, prefix_epoch = 0; };
class HiddenStatePool {
public:
    // Resume inputs are FP32 bridge outputs. Quantizing them silently changes
    // native Strict recovery, even though the KV planes themselves are FP16.
    explicit HiddenStatePool(size_t bytes = 64*MiB, size_t slot_bytes = 2048*sizeof(float));
    std::optional<HiddenLease> Reserve(uint64_t prefix_epoch);
    void Write(HiddenLease, const std::vector<float> &);
    std::vector<float> Read(HiddenLease) const;
    void MarkInFlight(HiddenLease);
    void MarkInFlight(const std::vector<HiddenLease> &); // all-or-nothing batch acquisition
    void Release(HiddenLease); // in-flight cancellation becomes Fenced
    void CompleteFence(HiddenLease); // only a completed device fence permits reuse
    LeaseState State(HiddenLease) const;
    std::array<size_t,3> Counts() const;
private:
    struct Entry { LeaseState state = LeaseState::Free; uint64_t generation = 0, epoch = 0; bool in_flight = false; };
    Entry & Validate(HiddenLease);
    const Entry & Validate(HiddenLease) const;
    mutable std::mutex mutex_;
    size_t slot_bytes_, cursor_ = 0;
    std::vector<Entry> entries_;
    std::vector<float> data_;
};
} // namespace heteroloop
