#include "runtime/session.h"
#include <algorithm>

namespace heteroloop {
StepOutput InferenceSession::AdvanceStep(const StepKey & key,int32_t input,unsigned depth,ReadMode mode,bool calibrated) {
    auto old=committed_.find(key);if(old!=committed_.end())return old->second;
    if(cancelled_)return {StepStatus::Cancelled,0,0,{}};
    ReadContract contract;contract.end=key.position;contract.round=depth;contract.prefix_epoch=key.epoch;contract.mode=mode;contract.low_risk_calibrated=calibrated;
    contract.allow_cross_backend=policy_.allow_calibrated_gpu_strict;
    GraphRequest r;r.id=next_id_++;r.begin=key.position;r.end=key.position+1;r.r_end=depth;r.tokens={input};r.device_generation=owner_.generation();r.export_features=true;
    ConfigureGraph(r,policy_);r.export_features=policy_.token_safety_guard;
    auto view=store_.AcquireRead(std::move(r),contract,policy_);
    if(!view.request)return {StepStatus::Blocked,0,0,{}};
    auto x=owner_.Submit(std::move(*view.request)).get();
    if(x.status!=BackendStatus::OK){store_.Cancel(x.request);return {StepStatus::Error,0,0,std::move(x)};}
    if(x.logits.empty()){store_.Cancel(x.request);return {StepStatus::Error,0,0,std::move(x)};}
    const int32_t sampled=int32_t(std::max_element(x.logits.begin(),x.logits.end())-x.logits.begin());
    if(owner_.Commit(x).get()!=CommitStatus::Committed)return {StepStatus::Error,0,0,std::move(x)};
    const auto receipt=store_.Receipt(x.request);
    if(!receipt||receipt->status!=CommitStatus::Committed)throw std::logic_error("missing KV commit receipt");
    const bool device_payload=bool(x.request.snapshot_reservation);
    x.request.snapshot_slices.reset();x.request.snapshot_reservation.reset();x.request.kv_transaction.reset();
    StepOutput out{StepStatus::Produced,sampled,receipt->commit_seq,std::move(x)};
    auto cached=out;
    if(device_payload){cached.result.slices.clear();cached.result.logits.clear();}
    committed_.emplace(key,std::move(cached));return out;
}
} // namespace heteroloop
