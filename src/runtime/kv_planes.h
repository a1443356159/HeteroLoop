#pragma once
#include "runtime/types.h"

namespace heteroloop {
class PagedExpansion {
public:
    static constexpr unsigned page_tokens = 256;
    virtual ~PagedExpansion() = default;
    virtual bool ReserveContiguousWindow(unsigned round, unsigned first_page, unsigned page_count) = 0;
};

// Storage only. Versions, read contracts and asynchronous publication belong to KvManager.
class ContiguousKVPlaneManager {
public:
    explicit ContiguousKVPlaneManager(unsigned capacity = 2048, unsigned words_per_layer = 4096);
    void Write(const KVSlice & slice);
    bool Matches(const KVSlice &) const;
    std::vector<uint16_t> Read(unsigned position, unsigned round) const;
    void Materialize(unsigned position, unsigned source, unsigned target);
    uint64_t bytes() const;
    unsigned words_per_token() const { return width_ * kPhysicalLayers; }
    unsigned capacity() const { return capacity_; }
private:
    unsigned capacity_, width_;
    std::array<std::vector<uint16_t>, kRounds * kPhysicalLayers> planes_;
};
} // namespace heteroloop
