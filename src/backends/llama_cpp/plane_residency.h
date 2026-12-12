#pragma once
#include "runtime/types.h"

namespace heteroloop {
// Owned by one backend thread and one set of persistent private planes.
// Only fenced imports are hits. A graph can overwrite its targets even if
// publication later fails, so invalidate them before every execution.
class PlaneResidency {
    std::shared_ptr<const int> owner_;
    uint64_t epoch_=0,generation_=0;
    std::vector<std::array<uint64_t,kRounds>> versions_;
public:
    void Begin(const GraphRequest & r){
        if(!r.snapshot.owner||r.snapshot.owner!=owner_||r.snapshot.prefix_epoch!=epoch_||r.device_generation!=generation_){
            owner_=r.snapshot.owner;epoch_=r.snapshot.prefix_epoch;generation_=r.device_generation;
            versions_.assign(r.snapshot.slots.size(),{});
        }
        for(unsigned p=r.begin;p<r.end&&p<versions_.size();++p)versions_[p]={};
    }
    bool Hit(const ReadStamp & s) const {
        return owner_&&s.version&&s.position<versions_.size()&&s.round&&s.round<=kRounds&&versions_[s.position][s.round-1]==s.version;
    }
    void Forget(const ReadStamp & s){versions_.at(s.position).at(s.round-1)=0;}
    void Fenced(const GraphRequest & r){
        for(const auto & s:r.read_set)if(s.position<r.begin)versions_.at(s.position).at(s.round-1)=s.version;
    }
};
}
