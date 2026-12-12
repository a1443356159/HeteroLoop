#include "runtime/memory_ledger.h"
#include <algorithm>
#include <algorithm>
#include <set>

namespace heteroloop {
PhysicalMemoryLedger::PhysicalMemoryLedger(uint64_t a, uint64_t b,uint64_t floor) : available_(a), budget_(b),floor_(floor) {}
bool PhysicalMemoryLedger::Fits(uint64_t total) const {
    if(total>budget_||available_<floor_||total>available_-floor_)return false;
    if(live_available_) {
        const auto growth=total>sampled_reserved_?total-sampled_reserved_:0;
        if(*live_available_<floor_||growth>*live_available_-floor_)return false;
    }
    return true;
}
std::optional<MemoryLease> PhysicalMemoryLedger::Reserve(const std::string & key, uint64_t n) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!n || key.empty()) return {};
    auto physical=physical_.find(key);
    if(physical!=physical_.end()) {
        if(physical->second.bytes!=n||physical->second.fenced_references)return {};
        const auto id=next_++;entries_.emplace(id,Entry{n,LeaseState::Live,key});
        ++physical->second.references;return MemoryLease{id,n};
    }
    if (n > budget_ || reserved_ > budget_-n || !Fits(reserved_+n)) return {};
    const auto id = next_++; entries_.emplace(id,Entry{n,LeaseState::Live,key});physical_.emplace(key,Physical{n,1,0});
    reserved_ += n; peak_ = std::max(peak_,reserved_); return MemoryLease{id,n};
}
std::optional<std::vector<MemoryLease>> PhysicalMemoryLedger::Reconcile(const std::vector<MemoryLease> & old,const std::vector<std::pair<std::string,uint64_t>> & allocations) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto entries=entries_;auto physical=physical_;uint64_t total=reserved_,next=next_;std::set<uint64_t> seen;
    for(auto l:old){
        auto e=entries.find(l.id);if(e==entries.end()||e->second.bytes!=l.bytes||!seen.insert(l.id).second)return {};
        auto p=physical.find(e->second.physical_id);
        if(e->second.state==LeaseState::Fenced)--p->second.fenced_references;
        if(--p->second.references==0){total-=p->second.bytes;physical.erase(p);}
        entries.erase(e);
    }
    std::vector<MemoryLease> result;
    for(const auto & allocation:allocations){
        const auto & key=allocation.first;const auto n=allocation.second;if(key.empty()||!n)return {};
        auto p=physical.find(key);
        if(p!=physical.end()){
            if(p->second.bytes!=n||p->second.fenced_references)return {};
            ++p->second.references;
        }else{
            if(n>budget_||total>budget_-n||!Fits(total+n))return {};
            physical.emplace(key,Physical{n,1,0});total+=n;
        }
        entries.emplace(next,Entry{n,LeaseState::Live,key});result.push_back({next++,n});
    }
    entries_.swap(entries);physical_.swap(physical);reserved_=total;next_=next;peak_=std::max(peak_,total);return result;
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
void PhysicalMemoryLedger::ObserveMemAvailable(uint64_t n) {
    std::lock_guard<std::mutex> lock(mutex_);live_available_=n;sampled_reserved_=reserved_;
}
uint64_t PhysicalMemoryLedger::reserved() const { std::lock_guard<std::mutex> lock(mutex_); return reserved_; }
uint64_t PhysicalMemoryLedger::peak() const { std::lock_guard<std::mutex> lock(mutex_); return peak_; }
uint64_t PhysicalMemoryLedger::headroom() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if(!Fits(reserved_))return 0;
    auto room=std::min(budget_,available_-floor_)-reserved_;
    if(live_available_){
        const auto live=*live_available_-floor_;
        if(reserved_>=sampled_reserved_)room=std::min(room,live-(reserved_-sampled_reserved_));
        else if(live<room)room=live+std::min(room-live,sampled_reserved_-reserved_);
    }
    return room;
}
bool PhysicalMemoryLedger::urgent() const { std::lock_guard<std::mutex> lock(mutex_); return !Fits(reserved_); }
uint64_t PhysicalMemoryLedger::KVBytes(unsigned l,unsigned h,unsigned k,unsigned v) {
    if (!l || l > kContextLimit || !h || h > 128 || !k || k > 1024 || !v || v > 1024) throw std::invalid_argument("model KV geometry");
    return uint64_t(l)*ModelLayout{}.planes()*h*(k+v)*sizeof(uint16_t);
}
} // namespace heteroloop
