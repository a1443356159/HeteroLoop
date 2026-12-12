#pragma once
#include "runtime/kv_manager.h"

namespace heteroloop {
// Owned by one backend thread and one set of persistent private planes.
// Only fenced imports are hits. A graph can overwrite its targets even if
// publication later fails, so invalidate them before every execution.
class PlaneResidency {
    std::shared_ptr<const int> owner_;
    uint64_t epoch_=0,generation_=0;
    std::vector<std::array<uint64_t,kRounds>> versions_;
    std::shared_ptr<KvTransaction> pending_;
    unsigned begin_=0,end_=0,first_=0,last_=0;
    void Reconcile(const GraphRequest & r){
        if(!r.snapshot.owner||r.snapshot.owner!=owner_||r.snapshot.prefix_epoch!=epoch_||r.device_generation!=generation_){
            owner_=r.snapshot.owner;epoch_=r.snapshot.prefix_epoch;generation_=r.device_generation;
            versions_.assign(r.snapshot.slots.size(),{});
        }else if(const auto version=PublishedRowVersion(pending_)){
            // This private buffer has not run another graph since the staged
            // write. A commit receipt proves the manager accepted its bytes.
            for(unsigned p=begin_;p<end_&&p<versions_.size();++p)
                for(unsigned q=first_;q<last_;++q)versions_[p][q]=version;
        }
        pending_.reset();
    }
public:
    std::vector<uint8_t> ResidentRows(const GraphRequest & r){
        Reconcile(r);
        std::vector<uint8_t> mask;mask.reserve(r.read_set.size());
        for(const auto & s:r.read_set)mask.push_back((s.position<r.begin||s.round<=r.r_begin)&&Hit(s));
        return mask;
    }
    void Begin(const GraphRequest & r){
        Reconcile(r);
        pending_=r.kv_transaction;begin_=r.begin;end_=r.end;first_=r.r_begin;last_=r.r_end;
        // Resuming from R3 writes R4 only. Its published R1..R3 remain usable.
        for(unsigned p=r.begin;p<r.end&&p<versions_.size();++p)
            for(unsigned q=r.r_begin;q<r.r_end;++q)versions_[p][q]=0;
    }
    bool Hit(const ReadStamp & s) const {
        return owner_&&s.version&&s.position<versions_.size()&&s.round&&s.round<=kRounds&&versions_[s.position][s.round-1]==s.version;
    }
    void Forget(const ReadStamp & s){versions_.at(s.position).at(s.round-1)=0;}
    void Fenced(const GraphRequest & r){
        for(const auto & s:r.read_set)if(s.position<r.begin||s.round<=r.r_begin)versions_.at(s.position).at(s.round-1)=s.version;
    }
};
}
