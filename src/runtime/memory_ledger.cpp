#include "runtime/memory_ledger.h"
#include <algorithm>

namespace heteroloop {
PhysicalMemoryLedger::PhysicalMemoryLedger(uint64_t a, uint64_t b) : available_(a), budget_(b) {}
std::optional<MemoryLease> PhysicalMemoryLedger::Reserve(const std::string & key, uint64_t n) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!n || key.empty()) return {};
    auto physical=physical_.find(key);
    if(physical!=physical_.end()) {
        if(physical->second.bytes!=n||physical->second.fenced_references)return {};
        const auto id=next_++;entries_.emplace(id,Entry{n,LeaseState::Live,key});
        ++physical->second.references;return MemoryLease{id,n};
    }
    if (n > budget_ || reserved_ > budget_-n || available_ < safety_floor || n > available_-safety_floor || reserved_ > available_-safety_floor-n) return {};
    const auto id = next_++; entries_.emplace(id,Entry{n,LeaseState::Live,key});physical_.emplace(key,Physical{n,1,0});
    reserved_ += n; peak_ = std::max(peak_,reserved_); return MemoryLease{id,n};
}
void PhysicalMemoryLedger::Fence(MemoryLease l) {
    std::lock_guard<std::mutex> lock(mutex_);auto & e=entries_.at(l.id);
    if(e.bytes!=l.bytes)throw std::logic_error("invalid memory lease size");
    if(e.state!=LeaseState::Fenced){e.state=LeaseState::Fenced;++physical_.at(e.physical_id).fenced_references;}
}
void PhysicalMemoryLedger::Release(MemoryLease l, bool complete) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto i = entries_.find(l.id); if (i == entries_.end() || i->second.bytes != l.bytes) throw std::logic_error("invalid memory lease");
    auto p=physical_.find(i->second.physical_id);
    if(!complete){if(i->second.state!=LeaseState::Fenced){i->second.state=LeaseState::Fenced;++p->second.fenced_references;}return;}
    if(i->second.state==LeaseState::Fenced)--p->second.fenced_references;
    if(--p->second.references==0){reserved_-=p->second.bytes;physical_.erase(p);}
    entries_.erase(i);
}
void PhysicalMemoryLedger::SetAvailable(uint64_t n) { std::lock_guard<std::mutex> lock(mutex_); available_ = n; }
uint64_t PhysicalMemoryLedger::reserved() const { std::lock_guard<std::mutex> lock(mutex_); return reserved_; }
uint64_t PhysicalMemoryLedger::peak() const { std::lock_guard<std::mutex> lock(mutex_); return peak_; }
bool PhysicalMemoryLedger::urgent() const { std::lock_guard<std::mutex> lock(mutex_); return available_ < safety_floor || reserved_ > available_-safety_floor; }
uint64_t PhysicalMemoryLedger::KVBytes(unsigned l,unsigned h,unsigned k,unsigned v) {
    if (!l || l > kContextLimit || !h || h > 128 || !k || k > 1024 || !v || v > 1024) throw std::invalid_argument("model KV geometry");
    return uint64_t(l)*4*24*h*(k+v)*2;
}
} // namespace heteroloop
