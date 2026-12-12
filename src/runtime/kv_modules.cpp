#include "runtime/kv_manager.h"
#include <algorithm>
#include <cmath>

namespace heteroloop {
namespace {
bool finite_state(const std::vector<float> & v,size_t size){
    return v.size()==size&&std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);});
}
// Higher per-loop history may be filled during a paused token. Neither the
// earlier read rounds nor the frozen input and output histories may change.
bool unchanged(const Snapshot & old,const Snapshot & now,unsigned end,unsigned depth){
    if(old.prefix_epoch!=now.prefix_epoch||old.length!=now.length)return false;
    for(unsigned p=0;p<end;++p){
        const auto & a=old.modules[p];const auto & b=now.modules[p];
        if(a.input!=b.input||a.output!=b.output)return false;
        if(now.layout.last()){
            if(a.ready!=b.ready||!a.ready||old.slots[p][a.ready-1].version!=now.slots[p][a.ready-1].version)return false;
        }else for(unsigned q=0;q<depth;++q)if(old.slots[p][q].version!=now.slots[p][q].version)return false;
    }
    return true;
}
}
std::optional<GraphRequest> KvManager::PrepareModule(GraphRequest r,ModuleTask task,const TokenExitPolicy & guard,
        const StagedResult * previous,std::optional<ModuleResume> resume){
    std::lock_guard<std::mutex> lock(mutex_);
    const unsigned pos=r.begin,d=r.r_end;
    const bool decode=task==ModuleTask::Decode,full=task==ModuleTask::FullRepair;
    if(!layout_.segmented()||pos>=state_.slots.size()||r.end!=pos+1||!d||d>layout_.loops||
       (full&&d!=layout_.loops)||(!decode&&!full&&task!=ModuleTask::CoreRepair)||
       r.modules||r.kv_transaction||r.snapshot_slices||r.snapshot_rows||r.snapshot_reservation||r.r_begin||!r.hidden.empty()||
       (decode?(r.tokens.size()!=1||resume.has_value()):(!r.tokens.empty()||previous)))
        throw std::invalid_argument("invalid segmented request");
    guard.Validate();
    if(guard.enabled&&(!decode||guard.signals!="latent"||d<guard.min_depth))
        throw std::invalid_argument("invalid segmented guard");
    if(stats_.closed||(decode?pos!=state_.length:pos>=state_.length))return {};
    const auto & current=state_.modules[pos];
    if(!decode&&(current.ready>d||(!full&&current.ready==d)))return {};
    if(full&&state_.full_output_prefix<pos)return {};
    if(!layout_.last()&&state_.exact_prefix[d-1]<pos)return {};
    if(layout_.last()&&state_.exact_prefix[decode?0:d-1]<pos)return {};
    for(unsigned p=0;p<pos;++p)if(!state_.modules[p].input||(decode&&!state_.modules[p].output))return {};

    auto m=std::make_shared<ModuleInputs>();m->task=task;m->width=planes_.width();m->guard=guard;
    r.token_continuation=false;
    if(previous){
        const auto & old=previous->request;
        if(!old.modules||old.modules->task!=ModuleTask::Decode||old.begin!=pos||old.r_end+1!=d||
           old.tokens!=r.tokens||!old.modules->guard.enabled||!guard.enabled||
           old.modules->guard.max_hidden_delta!=guard.max_hidden_delta||
           previous->status!=BackendStatus::OK||!previous->staging_visible||
           previous->reference_domain!=reference_domain_||previous->numeric!=NumericClass::REFERENCE||
           !previous->output_kv.empty()||!previous->logits.empty()||
           !finite_state(previous->hidden,layout_.checkpoint_words())||
           ValidatePreparedLocked(*previous,r.device_generation)!=CommitStatus::Committed||
           !unchanged(old.snapshot,state_,pos,old.r_end))return {};
        r.r_begin=old.r_end;r.hidden=previous->hidden;r.token_continuation=true;
        m->unpublished=previous->slices;m->input_kv=previous->input_kv;
    }
    if(!decode){
        if(!committed_inputs_[pos])return {};
        r.tokens={*committed_inputs_[pos]};
        if(resume){
            const auto & b=*resume;
            if(b.position!=pos||!b.round||b.round!=current.ready||b.prefix_epoch!=state_.prefix_epoch||
               b.version!=state_.slots[pos][b.round-1].version||!strict_slot(state_.slots[pos][b.round-1])||
               !finite_state(b.state,layout_.checkpoint_words()))return {};
            r.r_begin=b.round;r.hidden=std::move(resume->state);
        }
    }
    PruneTransactions();
    if(transactions_.size()>=max_pending_&&!previous)return {};
    r.skip_tok_embd=r.r_begin!=0;r.skip_lm_head=!decode;r.recovery=!decode&&r.r_begin;
    r.fixed_token_replay=!decode&&!r.r_begin;r.current_round_features=decode;
    r.snapshot=state_;r.read_set.clear();r.target_set.clear();
    const auto fixed=(r.r_begin?0:layout_.prelude)+(task==ModuleTask::CoreRepair?0:layout_.coda);
    const auto layers=uint64_t(pos)*(fixed+(layout_.last()?unsigned(d>r.r_begin):d-r.r_begin)*layout_.core);
    const auto staged=fixed+layout_.core*(decode?d:d-r.r_begin)+
        (previous?2*layout_.prelude+r.r_begin*layout_.core:0);
    if(capture_ledger_){
        static std::atomic<uint64_t> serial{0};
        auto ledger=capture_ledger_;
        auto lease=ledger->Reserve("module.graph."+std::to_string(++serial),
            (layers+staged)*m->width*sizeof(uint16_t)+2*layout_.checkpoint_words()*sizeof(float));
        if(!lease)return {};
        m->charge=std::shared_ptr<void>(new MemoryLease(*lease),[ledger](void * p){
            auto l=static_cast<MemoryLease *>(p);ledger->Release(*l,true);delete l;});
    }
    m->prefix.resize(pos);
    for(unsigned p=0;p<pos;++p){
        auto & row=m->prefix[p];
        if(!r.r_begin)row.input=planes_.ReadFixed(p,false);
        if(task!=ModuleTask::CoreRepair)row.output=planes_.ReadFixed(p,true);
        if(layout_.last()&&d>r.r_begin)row.core[0]=planes_.Read(p,state_.modules[p].ready);
        if(!layout_.last())for(unsigned q=r.r_begin;q<d;++q)row.core[q]=planes_.Read(p,q+1);
    }
    r.modules=std::move(m);
    if(previous)CancelLocked(previous->request.kv_transaction);
    return IssueLocked(std::move(r));
}
CommitStatus KvManager::CommitModule(const StagedResult & x){
    const auto & r=x.request;
    const unsigned p=r.begin,d=r.r_end;
    if(!r.modules||x.numeric!=NumericClass::REFERENCE)return CommitStatus::Invalid;
    if(r.snapshot.commit_seq!=state_.commit_seq)return CommitStatus::Conflict;
    const bool decode=r.modules->task==ModuleTask::Decode,write_output=r.modules->task!=ModuleTask::CoreRepair;
    const unsigned first=decode?0:r.r_begin;
    if(!finite_state(x.hidden,layout_.checkpoint_words())||x.slices.size()!=d-first||
       x.input_kv.size()!=(first?0:layout_.prelude*planes_.width())||
       x.output_kv.size()!=(write_output?layout_.coda*planes_.width():0)||
       (decode?(x.logits.empty()||!finite_state(x.logits,x.logits.size())):!x.logits.empty()))return CommitStatus::Invalid;
    if(decode&&r.modules->guard.enabled&&d<layout_.loops&&
       !CheckTokenConfidence(r.modules->guard,x.features,p,d).exit)return CommitStatus::Invalid;
    auto & v=state_.modules[p];
    if(v.input&&!first&&x.input_kv!=planes_.ReadFixed(p,false))return CommitStatus::Conflict;
    for(unsigned i=0;i<x.slices.size();++i){
        const auto & slice=x.slices[i];
        if(slice.position!=p||slice.round!=first+i+1||slice.data.size()!=planes_.words_per_token())return CommitStatus::Invalid;
        if(slice.round<=v.ready&&(!layout_.last()||slice.round==v.ready)&&!planes_.Matches(slice))return CommitStatus::Conflict;
    }
    const auto seq=state_.commit_seq+1;
    if(!v.input){planes_.WriteFixed(p,false,x.input_kv);v.input=seq;}
    auto invalidate=[&](Slot & slot){
        if(slot.valid)++stats_.invalidated_computed;
        slot.valid=false;slot.version=seq;
    };
    if(d>v.ready){
        if(layout_.last()){
            // Every later round can have read this single shared entry.
            if(v.ready)invalidate(state_.slots[p][v.ready-1]);
            for(unsigned i=p+1;i<state_.length;++i){
                auto & suffix=state_.modules[i];
                if(suffix.ready)invalidate(state_.slots[i][suffix.ready-1]);
                suffix.ready=0;suffix.output=suffix.output_source=suffix.output_depth=0;
            }
        }
        for(const auto & slice:x.slices){
            if(slice.round<=v.ready||(layout_.last()&&slice.round!=d))continue;
            planes_.Write(slice);
            state_.slots[p][slice.round-1]={true,true,true,slice.round,NumericClass::REFERENCE,
                ApproxQualityClass::EXACT_PREFIX,seq,state_.prefix_epoch};
        }
        v.ready=d;
    }
    if(write_output){
        planes_.WriteFixed(p,true,x.output_kv);
        v.output=seq;v.output_depth=d;v.output_source=state_.slots[p][d-1].version;
        for(unsigned i=p+1;i<state_.length;++i){
            auto & later=state_.modules[i];later.output=later.output_source=later.output_depth=0;
        }
    }
    if(decode){committed_inputs_[p]=r.tokens.front();++state_.length;}
    state_.commit_seq=seq;RecomputeFrontiers();published_.store(seq,std::memory_order_release);
    return CommitStatus::Committed;
}
std::vector<uint16_t> KvManager::ReadFixed(unsigned p,bool output) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if(!layout_.segmented()||p>=state_.length||!(output?state_.modules[p].output:state_.modules[p].input))
        throw std::out_of_range("unavailable fixed KV");
    return planes_.ReadFixed(p,output);
}
}
