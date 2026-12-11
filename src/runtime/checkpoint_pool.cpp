#include "runtime/checkpoint_pool.h"
#include "runtime/fp16.h"
#include <algorithm>
#include <set>

namespace heteroloop {
HiddenStatePool::HiddenStatePool(size_t bytes,size_t slot) : slot_bytes_(slot) {
    if (!slot || slot % sizeof(uint16_t) || bytes < slot || bytes > 64*MiB) throw std::invalid_argument("hidden pool geometry");
    entries_.resize(bytes/slot); data_.resize((bytes/slot)*(slot/sizeof(uint16_t)));
}
HiddenStatePool::Entry & HiddenStatePool::Validate(HiddenLease l) {
    auto & e = entries_.at(l.slot);
    if (e.generation != l.generation || e.epoch != l.prefix_epoch || e.state == LeaseState::Free) throw std::logic_error("stale hidden lease");
    return e;
}
const HiddenStatePool::Entry & HiddenStatePool::Validate(HiddenLease l) const { return const_cast<HiddenStatePool *>(this)->Validate(l); }
std::optional<HiddenLease> HiddenStatePool::Reserve(uint64_t epoch) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t n=0; n<entries_.size(); ++n) {
        const auto i = cursor_; cursor_ = (cursor_+1)%entries_.size(); auto & e = entries_[i];
        if (e.state == LeaseState::Free) { e.state = LeaseState::Live; e.epoch = epoch; ++e.generation; return HiddenLease{unsigned(i),e.generation,epoch}; }
    }
    return {};
}
void HiddenStatePool::Write(HiddenLease l,const std::vector<float> & v) {
    std::lock_guard<std::mutex> lock(mutex_); auto & e = Validate(l);
    if (e.state != LeaseState::Live || e.in_flight || v.size() > slot_bytes_/sizeof(uint16_t)) throw std::logic_error("hidden write conflict");
    std::transform(v.begin(),v.end(),data_.begin()+l.slot*(slot_bytes_/sizeof(uint16_t)),ToHalf);
}
std::vector<float> HiddenStatePool::Read(HiddenLease l) const {
    std::lock_guard<std::mutex> lock(mutex_); Validate(l);
    const auto b = data_.begin()+l.slot*(slot_bytes_/sizeof(uint16_t));
    std::vector<float> result(slot_bytes_/sizeof(uint16_t));std::transform(b,b+result.size(),result.begin(),FromHalf);return result;
}
void HiddenStatePool::MarkInFlight(HiddenLease l) { MarkInFlight(std::vector<HiddenLease>{l}); }
void HiddenStatePool::MarkInFlight(const std::vector<HiddenLease> & leases) {
    std::lock_guard<std::mutex> lock(mutex_);std::set<unsigned> slots;
    for(auto l:leases){const auto & e=Validate(l);if(e.state!=LeaseState::Live||e.in_flight||!slots.insert(l.slot).second)throw std::logic_error("fenced or already submitted hidden");}
    for(auto l:leases)Validate(l).in_flight=true;
}
void HiddenStatePool::Release(HiddenLease l) {
    std::lock_guard<std::mutex> lock(mutex_); auto & e=Validate(l);
    e.state = e.in_flight ? LeaseState::Fenced : LeaseState::Free;
}
void HiddenStatePool::CompleteFence(HiddenLease l) {
    std::lock_guard<std::mutex> lock(mutex_); auto & e=Validate(l); e.in_flight=false;
    if(e.state==LeaseState::Fenced) e.state=LeaseState::Free;
}
LeaseState HiddenStatePool::State(HiddenLease l) const { std::lock_guard<std::mutex> lock(mutex_); return Validate(l).state; }
std::array<size_t,3> HiddenStatePool::Counts() const {
    std::lock_guard<std::mutex> lock(mutex_); std::array<size_t,3> n{};
    for(const auto & e:entries_) ++n[static_cast<unsigned>(e.state)];
    return n;
}
} // namespace heteroloop
