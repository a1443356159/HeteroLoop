#include "backends/llama_cpp/device_backend.h"
#include <chrono>
#include <memory>
#include <cmath>

namespace heteroloop {
namespace {
struct DrainOnFailure {
    ggml_backend_t backend;
    bool visible=false;
    ~DrainOnFailure(){if(backend&&!visible)ggml_backend_synchronize(backend);}
};
}
LlamaCppHooks MakeLlamaDeviceHooks(std::function<LlamaDeviceBindings()> factory) {
    auto binding=std::make_shared<LlamaDeviceBindings>();
    LlamaCppHooks h;h.initialize=[binding,factory]{*binding=factory();if(!llama_hl_bind_owner(binding->backend)){if(binding->shutdown)binding->shutdown();throw std::runtime_error("llama backend ownership");}};
    h.resident=[binding](const GraphRequest & r){return binding->resident?binding->resident(r):std::vector<uint8_t>{};};
    h.native_storage=[binding]() -> NativeKvExport {
        if(!binding->native_storage)return {};
        return [weak=std::weak_ptr<LlamaDeviceBindings>(binding)](unsigned first,unsigned end){
            auto live=weak.lock();
            return live?live->native_storage(first,end):NativeKvSpan{};
        };
    };
    h.native_tail=[binding]() -> NativeKvTail {
        if(!binding->native_tail)return {};
        return [weak=std::weak_ptr<LlamaDeviceBindings>(binding)](unsigned position,unsigned depth){
            auto live=weak.lock();
            return live&&live->native_tail(position,depth);
        };
    };
    auto run=[binding](const GraphRequest & r,StagedResult * previous){
        // An import/graph/writeback failure can occur after queuing device work.
        // Drain it before the worker releases its snapshot and checkpoint leases.
        DrainOnFailure drain{binding->backend};
        StagedResult x;x.request=r;
        const auto initial=std::chrono::steady_clock::now();
        if(binding->prepare_workspace&&!binding->prepare_workspace()){x.status=BackendStatus::UNAVAILABLE;return x;}
        const auto importing=std::chrono::steady_clock::now();
        PolicyConfig policy;policy.transport_policy=r.transport_policy;policy.dmabuf_threshold_bytes=r.dmabuf_threshold_bytes;
        auto transfer=[&](TransferDirection direction,size_t bytes){
            const auto mode=AsymmetricTransport::Select(direction,bytes,binding->verified_dmabuf,policy);
            if(binding->transfer)return binding->transfer(direction,mode,r);
            return policy.transport_policy=="asymmetric"; // legacy import_snapshot owns the default transport
        };
        if(binding->gpu_worker&&!transfer(TransferDirection::HTP_TO_GPU_PREFIX_MIRROR,size_t(r.read_set.size())*24*4096*2)){x.status=BackendStatus::UNAVAILABLE;return x;}
        if(!binding->model||!binding->backend||!binding->import_snapshot||
           (previous&&(!binding->remember_paired||!binding->import_snapshot(previous->request)))||
           !binding->import_snapshot(r)){x.status=BackendStatus::INVALID;return x;}
        if(previous)binding->remember_paired(previous->request);
        llama_hl_request q;q.begin=r.begin;q.batch=r.end-r.begin;q.r_begin=r.r_begin;q.r_end=r.r_end;
        q.prefill=r.prefill;
        q.partial_prefill=r.partial_prefill;
        q.cuda_recovery=r.snapshot.reference_domain==ReferenceDomain::CUDA&&(r.recovery||r.fixed_token_replay);
        q.device_append=r.device_append;
        q.device_confidence=binding->device_confidence;
        q.native_prefill=r.prefill&&r.device_append;
        if(q.device_append&&(!binding->native_storage||binding->gpu_worker)){x.status=BackendStatus::INVALID;return x;}
        x.import_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-importing).count();
        q.skip_tok_embd=r.skip_tok_embd;q.skip_lm_head=r.skip_lm_head;q.export_features=r.export_features;
        q.token_continuation=r.token_continuation;q.current_round_features=r.current_round_features;q.export_attention_probe=r.export_attention_probe;
        q.graph_cache_enabled=r.graph_cache_enabled&&binding->graph_cache_enabled;
        q.workspace_limit_bytes=binding->workspace_limit_bytes;
        q.tokens=r.tokens;q.hidden=r.hidden;
        q.preview_r3=r.preview_r3;
        q.partial_projection=r.preview_r3&&r.snapshot.reference_domain==ReferenceDomain::CUDA;
        if(previous){
            q.pair_previous_r2=true;q.previous_position=previous->request.begin;
            q.wide_joint=previous->request.joint_projection!=JointProjection::Compact;
            q.native_joint=previous->request.joint_projection==JointProjection::Native;
            q.previous_count=previous->request.row_count();q.hidden=previous->request.hidden;
            q.previous_positions=previous->request.selected;q.previous_depth=previous->request.r_end;
        }
        std::shared_ptr<uint16_t> storage;
        if(binding->transfer_storage&&(!q.device_append||previous)){
            const auto words=((q.device_append?0:size_t(q.batch)*(q.r_end-q.r_begin))+(previous?(q.previous_depth-2)*q.previous_count:0))*24*4096;
            storage=binding->transfer_storage(words);
            if(storage){q.transfer=storage.get();q.transfer_words=words;}
        }
        const auto start=std::chrono::steady_clock::now();
        llama_hl_result y;
        const auto status=llama_hl_run(*binding->model,binding->backend,binding->planes,q,y);
        if(status!=GGML_STATUS_SUCCESS){x.status=BackendStatus::SYNC_FAIL;return x;}
        x.graph_compute_ms=y.graph_compute_ms;
        x.readback_ms=y.readback_ms;
        x.decode.setup=y.setup_ms;x.decode.inputs=y.input_ms;x.decode.outputs=y.output_ms;
        x.decode.features=y.features_ms;x.decode.confidence=y.confidence_ms;x.decode.kv=y.kv_ms;
        x.decode.graphs=1;x.decode.misses=!y.graph_cache_hit;
        x.decode.gpu_confidence=y.gpu_confidence;
        // Frozen rows are populated only for misses on the CUDA primary.
        if(r.snapshot_rows)for(const auto & v:*r.snapshot_rows)if(v)x.decode.import_bytes+=v->data.size()*sizeof(uint16_t);
        for(const auto & s:y.slices)x.decode.kv_bytes+=unsigned(s.data.size()*sizeof(uint16_t));
        if(r.prefill&&storage){x.packed_prefill=std::move(storage);x.packed_words=q.transfer_words;}
        const auto reconciling=std::chrono::steady_clock::now();
        if(binding->reconcile_workspace&&!binding->reconcile_workspace()){x.status=BackendStatus::UNAVAILABLE;return x;}
        x.decode.reconcile=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-reconciling).count();
        x.workspace_ms=std::chrono::duration<double,std::milli>(importing-initial).count()+x.decode.reconcile;
        x.elapsed_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        x.hidden=std::move(y.hidden);x.logits=std::move(y.logits);
        x.preview_q=std::move(y.preview_q);x.preview_k=std::move(y.preview_k);
        const bool complete=r.export_features&&r.r_begin==0&&std::isfinite(y.entropy)&&std::isfinite(y.margin)&&
            std::isfinite(y.exit_gate_prob)&&std::isfinite(y.far_attention_mass);
        x.features={r.begin,r.export_features?(r.current_round_features?r.r_end:1u):0u,y.entropy,y.margin,y.exit_gate_prob,y.far_attention_mass,complete,false,false,y.hidden_delta,
            r.export_features&&r.current_round_features&&std::isfinite(y.entropy)&&std::isfinite(y.margin)};
        for(auto & s:y.slices){
            auto & dst=previous&&s.round>2?*previous:x;
            dst.slices.push_back({s.position,s.round,std::move(s.data)});
        }
        if(binding->gpu_worker&&!transfer(TransferDirection::GPU_TO_HTP_WRITEBACK,size_t(r.end-r.begin)*(r.r_end-r.r_begin)*24*4096*2)){x.status=BackendStatus::SYNC_FAIL;return x;}
        drain.visible=AsymmetricTransport::PublishVisible(x,[&]{
            ggml_backend_synchronize(binding->backend);
            return !binding->producer_fence||binding->producer_fence();
        });
        x.device_published=q.device_append&&drain.visible;
        if(previous){previous->staging_visible=x.staging_visible;previous->status=x.status;}
        return x;
    };
    h.run=[run](const GraphRequest & r){return run(r,nullptr);};
    h.paired=[run](const GraphRequest & r,StagedResult & old){return run(r,&old);};
    h.reset=[binding](uint64_t g){if(binding->backend)llama_hl_clear_cache(binding->backend);return binding->reset&&binding->reset(g);};
    h.release_workspace=[binding]{if(binding->backend)llama_hl_clear_cache(binding->backend);if(binding->release_workspace)binding->release_workspace();};
    h.shutdown=[binding]{
        binding->device_confidence={}; // release CUDA scratch on the owning thread
        llama_hl_unbind_owner(binding->backend);
        if(binding->shutdown)binding->shutdown();
    };return h;
}
} // namespace heteroloop
