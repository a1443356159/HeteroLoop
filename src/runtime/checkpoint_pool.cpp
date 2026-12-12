#include "runtime/checkpoint_pool.h"
#include <algorithm>
#include <set>

namespace heteroloop {
HiddenStatePool::HiddenStatePool(size_t bytes,size_t slot) : slot_bytes_(slot) {
    if (!slot || slot % sizeof(float) || bytes < slot || bytes > 64*MiB) throw std::invalid_argument("hidden pool geometry");
    entries_.resize(bytes/slot);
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
        if (e.state == LeaseState::Free) {
            try { e.data.resize(slot_bytes_/sizeof(float)); }
            catch(const std::bad_alloc &) { return {}; } // committed inputs can be replayed
            e.state = LeaseState::Live; e.epoch = epoch; ++e.generation;
            return HiddenLease{unsigned(i),e.generation,epoch};
        }
    }
    return {};
}
void HiddenStatePool::Write(HiddenLease l,const std::vector<float> & v) {
    std::lock_guard<std::mutex> lock(mutex_); auto & e = Validate(l);
    if (e.state != LeaseState::Live || e.in_flight || v.size() > slot_bytes_/sizeof(float)) throw std::logic_error("hidden write conflict");
    std::copy(v.begin(),v.end(),e.data.begin());
    std::fill(e.data.begin()+v.size(),e.data.end(),0.f);
}
std::vector<float> HiddenStatePool::Read(HiddenLease l) const {
    std::lock_guard<std::mutex> lock(mutex_); return Validate(l).data;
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
    if(!e.in_flight)std::vector<float>().swap(e.data);
}
void HiddenStatePool::CompleteFence(HiddenLease l) {
    std::lock_guard<std::mutex> lock(mutex_); auto & e=Validate(l); e.in_flight=false;
    if(e.state==LeaseState::Fenced){e.state=LeaseState::Free;std::vector<float>().swap(e.data);}
}
LeaseState HiddenStatePool::State(HiddenLease l) const { std::lock_guard<std::mutex> lock(mutex_); return Validate(l).state; }
std::array<size_t,3> HiddenStatePool::Counts() const {
    std::lock_guard<std::mutex> lock(mutex_); std::array<size_t,3> n{};
    for(const auto & e:entries_) ++n[static_cast<unsigned>(e.state)];
    return n;
}
} // namespace heteroloop
