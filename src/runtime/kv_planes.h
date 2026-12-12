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
    explicit ContiguousKVPlaneManager(unsigned capacity = 2048, unsigned words_per_layer = 4096,ModelLayout layout={},bool lazy=false);
    void AllocateDense();
    void ReserveHost(unsigned begin,unsigned end);
    void DropHost(unsigned begin,unsigned end);
    uint64_t allocated_bytes() const;
    void Write(const KVSlice & slice);
    void WritePacked(unsigned begin,unsigned end,const uint16_t * data,size_t words);
    bool Matches(const KVSlice &) const;
    std::vector<uint16_t> Read(unsigned position, unsigned round) const;
    void Materialize(unsigned position, unsigned source, unsigned target);
    uint64_t bytes() const;
    unsigned words_per_token() const { return width_ * layout_.core; }
    unsigned width() const {return width_;}
    void WriteFixed(unsigned position,bool output,const std::vector<uint16_t> &);
    std::vector<uint16_t> ReadFixed(unsigned position,bool output) const;
    unsigned capacity() const { return capacity_; }
private:
    unsigned capacity_, width_;
    ModelLayout layout_;
    unsigned offset(unsigned round) const;
    std::vector<std::vector<uint16_t>> planes_;
    // Alternative host fallback for device-owned KV. One allocation per
    // materialized position, in [round][layer][K then V] order.
    std::vector<std::vector<uint16_t>> fallback_;
};
} // namespace heteroloop
