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
    std::shared_ptr<KvTransaction> paired_;
    unsigned paired_position_=0,paired_end_=0;
    unsigned begin_=0,end_=0,first_=0,last_=0;
    void Reconcile(const GraphRequest & r){
        const auto & s=r.snapshot;
        const bool same=s.owner&&s.owner==owner_&&r.device_generation==generation_&&versions_.size()==s.slots.size();
        const bool retained=s.reference_domain==ReferenceDomain::CUDA&&!s.layout.segmented()&&
            s.prefix_epoch==epoch_+1&&s.retained_prefix&&s.retained_prefix<=s.length&&s.length<=s.slots.size();
        if(!same||(s.prefix_epoch!=epoch_&&!retained)){
            owner_=r.snapshot.owner;epoch_=r.snapshot.prefix_epoch;generation_=r.device_generation;
            versions_.assign(r.snapshot.slots.size(),{});
        }else if(const auto version=PublishedRowVersion(pending_)){
            // This private buffer has not run another graph since the staged
            // write. A commit receipt proves the manager accepted its bytes.
            for(unsigned p=begin_;p<end_&&p<versions_.size();++p)
                for(unsigned q=first_;q<last_;++q)versions_[p][q]=version;
            if(const auto recovered=PublishedRowVersion(paired_))
                for(unsigned p=paired_position_;p<paired_end_;++p)
                    for(unsigned q=2;q<4;++q)versions_.at(p)[q]=recovered;
        }
        paired_.reset();
        pending_.reset();
        if(epoch_!=s.prefix_epoch){
            // Prompt truncation drained the writer. Revalidate only its certified
            // prefix, even if the discarded tail shared the same batch version.
            for(unsigned p=0;p<versions_.size();++p){
                if(p>=s.retained_prefix){versions_[p]={};continue;}
                for(unsigned q=0;q<kRounds;++q){
                    const auto & cell=s.slots[p][q];
                    if(!strict_slot(cell)||cell.epoch!=s.prefix_epoch||cell.version!=versions_[p][q])
                        versions_[p][q]=0;
                }
            }
            epoch_=s.prefix_epoch;
        }
    }
public:
    // Begin(previous) invalidated these planes before Begin(current).
    // Reuse them only if both sibling tickets subsequently committed.
    void RememberPaired(const GraphRequest & previous){
        paired_position_=previous.begin;paired_end_=previous.end;paired_=previous.kv_transaction;
    }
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
