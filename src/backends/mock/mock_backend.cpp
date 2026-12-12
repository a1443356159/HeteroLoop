#include "backends/mock/mock_backend.h"
#include "runtime/transport.h"
#include <algorithm>
#include <chrono>

namespace heteroloop {
MockBackend::MockBackend(Profile p,bool gpu,std::shared_ptr<MockProbe> probe,unsigned w,ReferenceDomain domain,bool secondary_reference):ExecutionBackend(domain,!gpu||secondary_reference),profile_(std::move(p)),gpu_(gpu),probe_(std::move(probe)),width_(w) {}
void MockBackend::BindOwner(std::thread::id id){if(owner_!=std::thread::id{}&&owner_!=id)throw std::logic_error("mock backend already bound");owner_=id;}
void MockBackend::AssertOwner() const {if(owner_!=std::this_thread::get_id())throw std::logic_error("cross-thread backend invocation");}
std::vector<float> MockBackend::MathHidden(int32_t t,unsigned p,unsigned d){return {float(t),float(p),float(d),float(t+int32_t(p)+int32_t(d))};}
uint16_t MockBackend::MathKV(int32_t t,unsigned p,unsigned r,unsigned w){return uint16_t(0x3000+((uint32_t(t)*17+p*13+r*7+w)%1024));}
StagedResult MockBackend::Execute(const GraphRequest & r) {
    AssertOwner();validate_graph(r,gpu_);
    StagedResult x;x.request=r;x.numeric=produces_reference()?NumericClass::REFERENCE:NumericClass::CROSS_BACKEND_FP16;x.reference_domain=reference_domain();
    if(r.device_generation!=generation_){x.status=BackendStatus::STALE_GENERATION;return x;}
    const unsigned active=++probe_->active;unsigned peak=probe_->max_active.load();
    while(active>peak&&!probe_->max_active.compare_exchange_weak(peak,active)){}
    struct Guard{std::atomic<unsigned> & a;~Guard(){--a;}}guard{probe_->active};
    {std::lock_guard<std::mutex> lock(probe_->mutex);probe_->order.push_back(r.id);probe_->token_batches.push_back(r.tokens);probe_->threads.push_back(std::this_thread::get_id());}
    if(probe_->on_execute)probe_->on_execute();
    if(probe_->wall_delay_ms.load())std::this_thread::sleep_for(std::chrono::milliseconds(probe_->wall_delay_ms.load()));
    const auto fault=probe_->next_fault.exchange(MockFault::None);
    if(fault==MockFault::SyncFail||fault==MockFault::Timeout){x.status=fault==MockFault::SyncFail?BackendStatus::SYNC_FAIL:BackendStatus::TIMEOUT;return x;}
    if(fault==MockFault::StaleGeneration)x.request.device_generation=0;
    if(fault==MockFault::PrefixMutation)++x.request.snapshot.prefix_epoch;
    if(fault==MockFault::EarlyToolReturn)x.status=BackendStatus::CANCELLED;
    const unsigned b=r.end-r.begin;
    const auto key=std::to_string((r.end+31)/32)+":"+std::to_string(b)+":"+std::to_string(r.r_begin)+":"+std::to_string(r.r_end)+":"+std::to_string(r.export_features);
    if(r.graph_cache_enabled&&graphs_.count(key))++probe_->graph_hits;
    else {++probe_->graph_builds;if(r.graph_cache_enabled)graphs_.insert(key);}
    if(gpu_) {
        PolicyConfig transport;transport.transport_policy=r.transport_policy;transport.dmabuf_threshold_bytes=r.dmabuf_threshold_bytes;
        for(auto direction:{TransferDirection::HTP_TO_GPU_PREFIX_MIRROR,TransferDirection::GPU_TO_HTP_WRITEBACK}) {
            const size_t bytes=direction==TransferDirection::HTP_TO_GPU_PREFIX_MIRROR?size_t(r.begin)*24*4*width_*2:size_t(b)*(r.r_end-r.r_begin)*24*width_*2;
            if(AsymmetricTransport::Select(direction,bytes,true,transport)==TransportMode::DMABUF_ZERO_COPY)++probe_->dmabuf_transfers;
            else ++probe_->staging_transfers;
        }
    }
    x.elapsed_ms=(gpu_?profile_.GpuBatch(r.snapshot.length,b):profile_.HtpRound(r.snapshot.length)*b)*(r.r_end-r.r_begin);
    if(gpu_)x.elapsed_ms+=profile_.staging_ms();
    for(unsigned p=r.begin;p<r.end;++p) {
        const int32_t token=r.recovery?int32_t(r.hidden.at((p-r.begin)*4)):r.tokens[p-r.begin];
        for(unsigned q=r.r_begin+1;q<=r.r_end;++q) {
            KVSlice s{p,q,{}};s.data.resize(width_*24);
            for(unsigned w=0;w<s.data.size();++w)s.data[w]=MathKV(token,p,q,w)+(gpu_&&!produces_reference()?1:0);
            x.slices.push_back(std::move(s));
        }
        if(r.export_hidden){auto h=MathHidden(token,p,r.r_end);x.hidden.insert(x.hidden.end(),h.begin(),h.end());}
        if(!r.skip_lm_head&&(!r.prefill||p+1==r.end))x.logits.insert(x.logits.end(),{float(token+r.r_end),0.2f,0.1f});
    }
    x.features.observed_position=r.begin;x.features.computed_depth=r.current_round_features?r.r_end:1;
    x.features.valid=r.export_features;
    x.features.hidden_delta=0.1;
    x.features.current_round_observed=r.current_round_features&&r.export_features;
    if(probe_->transform_result)probe_->transform_result(r,x);
    x.exact_dependency=true;
    AsymmetricTransport::PublishVisible(x,[fault]{return fault!=MockFault::EarlyVisibility;});
    return x;
}
bool MockBackend::Reset(uint64_t g){AssertOwner();generation_=g;graphs_.clear();return true;}
void MockBackend::ReleaseWorkspace(){AssertOwner();graphs_.clear();++probe_->workspace_releases;}
void MockBackend::Shutdown(){AssertOwner();}
} // namespace heteroloop
