#include "runtime/kv_planes.h"
// V1 dense physical layout; all logical consistency lives in kv_manager.cpp.
#include <algorithm>

namespace heteroloop {
ContiguousKVPlaneManager::ContiguousKVPlaneManager(unsigned capacity, unsigned width) : capacity_(capacity), width_(width) {
    if (!capacity || capacity > kContextLimit || !width || width > 4096) throw std::invalid_argument("KV capacity/width");
    for (auto & p : planes_) p.resize(size_t(capacity) * width);
}
void ContiguousKVPlaneManager::Write(const KVSlice & s) {
    if (s.position >= capacity_ || !s.round || s.round > 4 || s.data.size() != words_per_token())
        throw std::invalid_argument("KV slice layout");
    for (unsigned l = 0; l < kPhysicalLayers; ++l)
        std::copy_n(s.data.begin() + l * width_, width_, planes_[(s.round - 1) * kPhysicalLayers + l].begin() + s.position * width_);
}
std::vector<uint16_t> ContiguousKVPlaneManager::Read(unsigned p, unsigned r) const {
    if (p >= capacity_ || !r || r > 4) throw std::out_of_range("KV coordinate");
    std::vector<uint16_t> result(words_per_token());
    for (unsigned l = 0; l < kPhysicalLayers; ++l)
        std::copy_n(planes_[(r - 1) * kPhysicalLayers + l].begin() + p * width_, width_, result.begin() + l * width_);
    return result;
}
void ContiguousKVPlaneManager::Materialize(unsigned p, unsigned s, unsigned t) { Write({p, t, Read(p, s)}); }
uint64_t ContiguousKVPlaneManager::bytes() const { return uint64_t(capacity_) * width_ * kPhysicalLayers * kRounds * sizeof(uint16_t); }
} // namespace heteroloop
