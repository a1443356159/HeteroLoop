#include "backends/llama_cpp/device_backend.h"
#include <chrono>
#include <memory>

namespace heteroloop {
LlamaCppHooks MakeLlamaDeviceHooks(std::function<LlamaDeviceBindings()> factory) {
    auto binding=std::make_shared<LlamaDeviceBindings>();
    LlamaCppHooks h;h.initialize=[binding,factory]{*binding=factory();if(!llama_hl_bind_owner(binding->backend))throw std::runtime_error("llama backend ownership");};
    h.run=[binding](const GraphRequest & r){
        StagedResult x;x.request=r;
        if(!binding->model||!binding->backend||!binding->import_snapshot||!binding->import_snapshot(r)){x.status=BackendStatus::INVALID;return x;}
        llama_hl_request q;q.begin=r.begin;q.batch=r.end-r.begin;q.r_begin=r.r_begin;q.r_end=r.r_end;
        q.skip_tok_embd=r.skip_tok_embd;q.skip_lm_head=r.skip_lm_head;q.export_features=r.export_features;
        q.tokens=r.tokens;q.hidden=r.hidden;
        const auto start=std::chrono::steady_clock::now();
        llama_hl_result y;
        const auto status=llama_hl_run(*binding->model,binding->backend,binding->planes,q,y);
        if(status!=GGML_STATUS_SUCCESS){x.status=BackendStatus::SYNC_FAIL;return x;}
        x.elapsed_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        x.hidden=std::move(y.hidden);x.logits=std::move(y.logits);
        x.features={r.begin,1,y.entropy,y.margin,y.exit_gate_prob,y.far_attention_mass,r.export_features,false,false};
        for(auto & s:y.slices)x.slices.push_back({s.position,s.round,std::move(s.data)});
        // llama_hl_run synchronizes before tensor readback and return.
        x.staging_visible=true;return x;
    };
    h.reset=[binding](uint64_t g){if(binding->backend)llama_hl_clear_cache(binding->backend);return binding->reset&&binding->reset(g);};
    h.release_workspace=[binding]{if(binding->backend)llama_hl_clear_cache(binding->backend);if(binding->release_workspace)binding->release_workspace();};
    h.shutdown=[binding]{llama_hl_unbind_owner(binding->backend);if(binding->shutdown)binding->shutdown();};return h;
}
} // namespace heteroloop
