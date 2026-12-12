#include "backends/llama_cpp/adapter.h"

namespace heteroloop {
LlamaCppAdapter::LlamaCppAdapter(LlamaCppHooks h,bool gpu,ReferenceDomain domain,bool secondary_reference):ExecutionBackend(domain,!gpu||secondary_reference),hooks_(std::move(h)),gpu_(gpu){
    if(!hooks_.run||!hooks_.reset)throw std::invalid_argument("llama hooks incomplete");
}
void LlamaCppAdapter::AssertOwner() const {if(owner_!=std::this_thread::get_id())throw std::logic_error("llama backend called outside owner");}
void LlamaCppAdapter::BindOwner(std::thread::id id){
    if(owner_!=std::thread::id{})throw std::logic_error("llama owner already bound");
    owner_=id;
    if(hooks_.initialize)hooks_.initialize();
}
StagedResult LlamaCppAdapter::Execute(const GraphRequest & r){
    AssertOwner();validate_graph(r,gpu_);
    if(gpu_&&r.prefill)throw std::logic_error("primary prefill only");
    if(r.snapshot.reference_domain!=reference_domain())throw std::logic_error("backend/KV reference domain mismatch");
    auto x=hooks_.run(r);
    if(x.request.id!=r.id||x.request.revision!=r.revision||x.request.device_generation!=r.device_generation)x.status=BackendStatus::STALE_GENERATION;
    if(x.status==BackendStatus::OK&&!x.staging_visible)x.status=BackendStatus::SYNC_FAIL;
    x.numeric=produces_reference()?NumericClass::REFERENCE:NumericClass::CROSS_BACKEND_FP16;
    x.reference_domain=reference_domain();return x;
}
StagedResult LlamaCppAdapter::ExecuteWithPrevious(const GraphRequest & r,StagedResult & old){
    AssertOwner();
    if(gpu_||reference_domain()!=ReferenceDomain::CUDA||!hooks_.paired||
       r.snapshot.reference_domain!=reference_domain()||old.request.snapshot.reference_domain!=reference_domain())
        throw std::logic_error("paired graph requires a CUDA primary");
    const auto ticket=old.request.kv_transaction;
    auto x=hooks_.paired(r,old);
    if(x.request.kv_transaction!=r.kv_transaction||old.request.kv_transaction!=ticket||
       x.request.id!=r.id||x.request.revision!=r.revision||x.request.device_generation!=r.device_generation)
        x.status=BackendStatus::STALE_GENERATION;
    if(x.status==BackendStatus::OK&&(!x.staging_visible||!old.staging_visible||
       old.status!=BackendStatus::OK||x.device_published!=r.device_append||x.slices.size()!=(r.device_append?0u:2u)||
       old.slices.size()!=old.request.row_count()*(old.request.r_end-2)))
        x.status=BackendStatus::SYNC_FAIL;
    old.status=x.status;
    old.reference_domain=x.reference_domain=reference_domain();
    old.numeric=x.numeric=NumericClass::REFERENCE;
    return x;
}
bool LlamaCppAdapter::Reset(uint64_t g){AssertOwner();return hooks_.reset(g);}
void LlamaCppAdapter::ReleaseWorkspace(){AssertOwner();if(hooks_.release_workspace)hooks_.release_workspace();}
void LlamaCppAdapter::Shutdown(){AssertOwner();if(hooks_.shutdown)hooks_.shutdown();}
} // namespace heteroloop
