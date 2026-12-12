#include "runtime/r2_pipeline.h"
#include <algorithm>
#include <cmath>

namespace heteroloop {
namespace {
struct Ticket {
    KvManager & kv;
    const GraphRequest & request;
    ~Ticket(){kv.Cancel(request);}
};
void check(const StagedResult & x,bool output){
    if(x.status!=BackendStatus::OK||!x.staging_visible||x.reference_domain!=ReferenceDomain::CUDA||
       x.numeric!=NumericClass::REFERENCE||output!=!x.logits.empty()||
       !std::all_of(x.logits.begin(),x.logits.end(),[](float z){return std::isfinite(z);}))
        throw std::runtime_error("invalid CUDA pipeline result");
}
}

unsigned R2ReadySpan::LeadingR3(const Snapshot & s,unsigned target_end,unsigned rounds,const Lookup & lookup){
    const unsigned first=s.exact_prefix[3],next=s.exact_prefix[2];
    if(s.layout.segmented()||s.reference_domain!=ReferenceDomain::CUDA||s.length>s.slots.size()||
       s.exact_prefix[1]!=s.length||first>=next||next>=target_end||target_end>s.length||
       rounds<next-first+2)return 0;
    for(unsigned p=first;p<=next;++p){
        const unsigned depth=p==next?2:3;
        const auto stamp=lookup(p);
        const auto & cell=s.slots[p][depth-1];
        if(!stamp||stamp->position!=p||stamp->round!=depth||stamp->prefix_epoch!=s.prefix_epoch||
           !strict_slot(cell)||cell.epoch!=s.prefix_epoch||!cell.version||cell.version!=stamp->version)return 0;
    }
    return next-first;
}
R2ReadySpan R2ReadySpan::Inspect(const Snapshot & s,unsigned target_end,unsigned cap,const Lookup & lookup){
    R2ReadySpan span{s.exact_prefix[3],0};
    if(s.layout.segmented()||s.reference_domain!=ReferenceDomain::CUDA||s.length>s.slots.size()||
       s.exact_prefix[1]!=s.length||s.exact_prefix[2]!=span.begin||target_end>s.length)return span;
    for(unsigned p=span.begin;p<target_end&&span.ready<std::min(cap,kMaxWideRepairs);++p){
        const auto stamp=lookup(p);
        const auto & cell=s.slots[p][1];
        if(!stamp||stamp->position!=p||stamp->round!=2||stamp->prefix_epoch!=s.prefix_epoch||
           !strict_slot(cell)||cell.epoch!=s.prefix_epoch||!cell.version||cell.version!=stamp->version)break;
        ++span.ready;
    }
    return span;
}
unsigned R2ReadySpan::Width(unsigned limit,unsigned steps_left,bool coalesce) const {
    const unsigned cap=std::min(kMaxWideRepairs,limit),n=std::min(ready,cap);
    // Near the output boundary, use smaller graphs to avoid a large drain.
    if(coalesce&&n<cap&&(!steps_left||steps_left>n))return 0;
    return n;
}
R2Pipeline::R2Pipeline(KvManager & kv,HtpOwner & owner,PolicyConfig p,LoopSchedule mode,unsigned width,JointProjection projection)
    :kv_(kv),owner_(owner),policy_(std::move(p)),mode_(mode),width_(width),projection_(projection){
    if((mode_!=LoopSchedule::Wide&&(width_||projection_!=JointProjection::Compact))||
       width_>JointLimit(projection_,policy_.max_gpu_batch)||width_>policy_.max_span_len)
        throw std::invalid_argument("invalid joint width or mode");
    const auto s=kv_.AcquireSnapshot();
    if(s.reference_domain!=ReferenceDomain::CUDA||s.layout.segmented()||s.length!=s.exact_prefix[3]||
       !kv_.HasNativeStorage()||owner_.reference_domain()!=ReferenceDomain::CUDA)
        throw std::invalid_argument("expected strict CUDA Ouro prefix");
    policy_.barrier_mode_override="strict";
    epoch_=s.prefix_epoch;position_=s.length;
}
GraphRequest R2Pipeline::Input(const std::vector<int32_t> & ids,unsigned depth,bool prefill){
    GraphRequest r;r.id=++id_;r.begin=position_;r.end=position_+unsigned(ids.size());
    r.r_end=depth;r.tokens=ids;r.prefill=prefill;r.device_generation=owner_.generation();
    r.snapshot.reference_domain=kv_.reference_domain(); // AcquireRead validates width before capturing the snapshot.
    ConfigureGraph(r,policy_);
    ReadContract read;read.end=position_;read.round=depth;read.prefix_epoch=epoch_;read.mode=ReadMode::STRICT_RECOVERY;
    auto view=kv_.AcquireRead(std::move(r),read,policy_,true);
    if(!view.request)throw std::runtime_error("missing strict decode prefix");
    return std::move(*view.request);
}
GraphRequest R2Pipeline::Resume(unsigned count,bool joint){
    if(!count||count>(mode_==LoopSchedule::Wide?(joint?width_:32u):4u)||count>queue_.size())
        throw std::logic_error("invalid recovery width");
    GraphRequest r;r.id=++id_;r.device_generation=owner_.generation();
    r.begin=queue_.front().boundary.position;r.end=r.begin+count;
    r.recovery=r.skip_tok_embd=r.skip_lm_head=true;r.r_begin=2;r.r_end=4;r.export_hidden=false;
    if(joint)r.joint_projection=projection_;
    else if(mode_==LoopSchedule::Wide&&count>1)r.partial_prefill=r.export_hidden=true;
    ConfigureGraph(r,policy_);
    if(kv_.AcquireSnapshot().exact_prefix[3]!=r.begin)throw std::runtime_error("hole before recovery");
    std::vector<KvResumeBoundary> stamps;
    for(unsigned i=0;i<count;++i){
        const auto & row=queue_[i];stamps.push_back(row.boundary);
        r.hidden.insert(r.hidden.end(),row.hidden.begin(),row.hidden.end());
    }
    return kv_.PrepareRecovery(std::move(r),stamps,true);
}
void R2Pipeline::Record(const StagedResult & x){
    ++timing_.graphs;timing_.graph_ms+=x.graph_compute_ms;
    timing_.workspace_ms+=x.workspace_ms;
    timing_.backend_ms+=x.backend_wall_ms;timing_.readback_ms+=x.readback_ms;
}
void R2Pipeline::Publish(StagedResult & x){
    // Foreground logits and checkpoints stay on the coordinator. For a partial
    // drain the owner must validate the entire output matrix before publication.
    StagedResult payload;payload.request=x.request;payload.status=x.status;
    payload.reference_domain=x.reference_domain;payload.numeric=x.numeric;
    payload.slices=std::move(x.slices);payload.staging_visible=x.staging_visible;
    payload.device_published=x.device_published;
    if(x.request.partial_prefill){
        payload.hidden=std::move(x.hidden);
        payload.logits=std::move(x.logits);
    }
    if(owner_.Commit(std::move(payload)).get()!=CommitStatus::Committed)
        throw std::runtime_error("pipeline KV commit rejected");
    if(x.request.recovery){
        ++timing_.repair_batches;
        for(unsigned i=x.request.begin;i<x.request.end;++i){queue_.pop_front();++timing_.repair_tokens;}
    }else position_=x.request.end;
}
StagedResult R2Pipeline::Prefill(const std::vector<int32_t> & ids){
    if(!queue_.empty())throw std::logic_error("drain before prefill");
    auto r=Input(ids,4,true);Ticket guard{kv_,r};
    auto x=owner_.Submit(r).get();check(x,true);Publish(x);return x;
}
void R2Pipeline::CatchUp(unsigned n){
    auto r=Resume(n);Ticket guard{kv_,r};
    auto x=owner_.Submit(r).get();check(x,false);Record(x);Publish(x);
}
StagedResult R2Pipeline::Advance(int32_t token,unsigned steps_left){
    if((mode_==LoopSchedule::Serial&&!queue_.empty())||
       (mode_==LoopSchedule::Delayed4&&queue_.size()==4))Drain();
    const bool full=mode_==LoopSchedule::Full;
    auto r=Input({token},full?4:2);Ticket current{kv_,r};
    StagedResult x;
    const unsigned cap=mode_==LoopSchedule::Wide?width_:std::min(policy_.max_gpu_batch,mode_==LoopSchedule::Pack3?3u:
        mode_==LoopSchedule::Pack2?2u:mode_==LoopSchedule::Paired?1u:0u);
    unsigned width=0;
    if(cap&&!queue_.empty()){
        const auto front=queue_.front().boundary.position;
        const auto span=R2ReadySpan::Inspect(r.snapshot,r.begin,cap,[&](unsigned p)->std::optional<KvResumeBoundary>{
            if(p<front||p-front>=queue_.size())return {};
            return queue_[p-front].boundary;
        });
        if(span.begin!=front||span.ready!=std::min(cap,pending()))throw std::runtime_error("stale queued R2 checkpoint");
        // Benchmark fixed widths without peeking at the remaining output length.
        width=span.Width(cap,mode_==LoopSchedule::Wide?0:steps_left,true);
    }
    ++timing_.widths[width];
    if(width){
        auto b=Resume(width,true);Ticket previous{kv_,b};
        auto pair=owner_.RunPairedR2(r,b);
        x=std::move(pair.first);check(x,true);check(pair.second,false);
        // The older write covers only R3/4. The newer ticket reads R1/2.
        // The completed recovery remains valid if the append is cancelled.
        Publish(pair.second);++timing_.paired;
    }else{x=owner_.Submit(r).get();check(x,true);}
    Record(x);
    if(!full&&(x.hidden.size()!=2048||!std::all_of(x.hidden.begin(),x.hidden.end(),
       [](float v){return std::isfinite(v);})))throw std::runtime_error("missing R2 checkpoint");
    Publish(x);
    if(!full&&mode_!=LoopSchedule::Shallow){
        const auto receipt=kv_.Receipt(x.request);
        if(!receipt||!receipt->commit_seq)throw std::runtime_error("missing checkpoint stamp");
        queue_.push_back({{r.begin,2,receipt->commit_seq,epoch_},std::move(x.hidden)});
        timing_.peak_pending=std::max(timing_.peak_pending,pending());
    }
    return x;
}
void R2Pipeline::Drain(){
    if(mode_==LoopSchedule::Wide){
        const auto cap=std::min(policy_.strict_batch,policy_.max_span_len);
        while(!queue_.empty())CatchUp(std::min(cap,pending()));
        return;
    }
    while(!queue_.empty())CatchUp(queue_.size()>=4?4:queue_.size()>=2?2:1);
}
std::vector<float> R2Pipeline::Probe(int32_t token){
    auto r=Input({token},4);Ticket guard{kv_,r};
    auto x=owner_.Submit(r).get();check(x,true);
    return std::move(x.logits);
}
} // namespace heteroloop
