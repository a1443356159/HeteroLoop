#include "platform/cuda/device_factory.h"
#include "platform/android/probes.h"
#if defined(HETEROLOOP_CUDA_BACKEND)
#include "platform/cuda/decode_ops.h"
#include "backends/llama_cpp/owned_state.h"
#include "ggml-cuda.h"
#endif

namespace heteroloop {
void CudaOptions::Validate() const {
    policy.Validate();
    if(model.empty()||!capacity||capacity>2048||capacity%32||!workspace_bytes||!driver_private_bytes||vram_floor_bytes<512*MiB)
        throw std::invalid_argument("CUDA requires model, 32-aligned capacity <=2048 and VRAM floor >=512MiB");
    if(policy.transport_policy=="dmabuf_only")throw std::invalid_argument("CUDA accuracy uses explicit FP16 staging, not Android DMA-BUF");
    if(policy.allow_calibrated_gpu_strict)throw std::invalid_argument("CUDA uses a same-backend reference domain, not a calibrated Hexagon/OpenCL contract");
}
CudaDeviceFactory::CudaDeviceFactory(CudaOptions o,std::shared_ptr<PhysicalMemoryLedger> memory):options_(std::move(o)),host_memory_(std::move(memory)){options_.Validate();if(!host_memory_)throw std::invalid_argument("CUDA host ledger required");}
#if defined(HETEROLOOP_CUDA_BACKEND)
namespace {
// One buffer per worker. A reference held by an uncommitted result forbids
// reuse, including after cancellation. Fall back to the ordinary copy path
// when a lease is still active or pinned allocation is unavailable.
struct TransferPool {
    std::shared_ptr<PhysicalMemoryLedger> host;
    std::shared_ptr<uint16_t> base;
    size_t capacity=0;
    std::shared_ptr<uint16_t> Acquire(size_t words){
        if(base&&base.use_count()!=1)return {};
        if(words<=capacity&&base)return base;
        base.reset();capacity=0;
        static std::atomic<uint64_t> next{0};
        auto lease=host->Reserve("cuda.transfer."+std::to_string(++next),words*sizeof(uint16_t));
        if(!lease)return {};
        auto * buffer=ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(),words*sizeof(uint16_t));
        if(!buffer||ggml_backend_buffer_get_type(buffer)!=ggml_backend_cuda_host_buffer_type()||
           !ggml_backend_buffer_is_host(buffer)||ggml_backend_buffer_get_size(buffer)!=lease->bytes){
            if(buffer)ggml_backend_buffer_free(buffer);
            host->Release(*lease,true);return {};
        }
        base=std::shared_ptr<uint16_t>(static_cast<uint16_t *>(ggml_backend_buffer_get_base(buffer)),
            [buffer,memory=host,l=*lease](uint16_t *){ggml_backend_buffer_free(buffer);memory->Release(l,true);});
        capacity=words;
        return base;
    }
};
// Discrete VRAM and host-authoritative KV have distinct physical budgets.
// CUDA discovery and allocation are deferred to the owning submission thread.
struct CudaResidency {
    std::shared_ptr<PhysicalMemoryLedger> ledger;
    std::shared_ptr<PhysicalMemoryLedger> host;
    ggml_backend_dev_t device=nullptr;
    uint64_t floor=0;
    bool discrete=false;
    bool refresh(uint64_t * free_bytes=nullptr,double * query_ms=nullptr){
        const auto start=MonotonicMs();
        size_t available=0,total=0;
        if(discrete){
            if(!cuda::LiveMemory(available,total))return false;
        }else ggml_backend_dev_memory(device,&available,&total);
        if(query_ms)*query_ms=MonotonicMs()-start;
        if(free_bytes)*free_bytes=available;
        if(!available||available<floor)return false;
        ledger->ObserveMemAvailable(available);return !ledger->urgent();
    }
};
LlamaDeviceBindings binding(const CudaOptions & o,const std::shared_ptr<CudaResidency> & memory,bool secondary) {
    auto reg=ggml_backend_cuda_reg();
    if(!reg||o.device>=ggml_backend_reg_dev_count(reg))throw std::runtime_error("requested CUDA device unavailable");
    auto dev=ggml_backend_reg_dev_get(reg,o.device);
    if(!memory->ledger){
        size_t available=0,total=0;ggml_backend_dev_memory(dev,&available,&total);
        if(available<=o.vram_floor_bytes)throw std::runtime_error("CUDA VRAM admission failed");
        memory->device=dev;memory->floor=o.vram_floor_bytes;
        memory->discrete=o.direct_probe&&ggml_backend_reg_dev_count(reg)==1&&cuda::SingleDiscreteDevice();
        memory->ledger=std::make_shared<PhysicalMemoryLedger>(available,available,o.vram_floor_bytes);
    }
    if(memory->device!=dev||!memory->refresh())throw std::runtime_error("CUDA paired residency admission failed");
    auto s=CreateOwnedLlamaState({o.model,o.capacity,o.workspace_bytes,o.driver_private_bytes},memory->ledger,
        secondary?"cuda.recovery":"cuda.foreground",dev);
    if(o.telemetry)o.telemetry->Emit("cuda_backend",MonotonicMs(),{
        {"device_index",int(o.device)},{"description",ggml_backend_dev_description(dev)},
        {"role",secondary?"recovery":"foreground"},{"reference_domain","cuda"},
        {"same_physical_gpu",true},{"heterogeneous_hardware",false},{"transport","host_fp16_staging"},
        {"native_kv_available",!secondary&&o.native_storage},
        {"direct_vram_probe",memory->discrete},{"device_confidence",memory->discrete&&!secondary&&o.device_confidence},
        {"native_tail_available",memory->discrete&&!secondary&&o.native_storage&&o.native_tail},
        {"kv_bytes",double(ggml_backend_buffer_get_size(s->planes_buffer))},
        {"vram_reserved_bytes",double(memory->ledger->reserved())},{"vram_peak_bytes",double(memory->ledger->peak())}});
    LlamaDeviceBindings b;b.model=s->model;b.backend=s->backend;b.planes=s->planes;
    b.gpu_worker=secondary;b.graph_cache_enabled=o.policy.graph_cache_enabled;b.workspace_limit_bytes=o.workspace_bytes;
    b.import_snapshot=[s](const GraphRequest & r){return s->import(r,true);};
    if(!secondary)b.remember_paired=[s](const GraphRequest & r){s->residency.RememberPaired(r);};
    if(!secondary)b.resident=[s](const GraphRequest & r){return s->residency.ResidentRows(r);};
    auto pool=std::make_shared<TransferPool>();pool->host=memory->host;
    b.transfer_storage=[pool](size_t words){return pool->Acquire(words);};
    if(!secondary&&memory->discrete&&o.device_confidence){
        // One tiny allocation per owner. The stream is drained inside each
        // operation, so a following token can safely reuse its storage.
        auto type=ggml_backend_dev_buffer_type(dev);
        auto ledger=memory->ledger;
        auto lease=ledger->Reserve("cuda.confidence",cuda::confidence_bytes);
        if(!lease)throw std::runtime_error("CUDA confidence budget");
        auto scratch=std::shared_ptr<ggml_backend_buffer>(ggml_backend_buft_alloc_buffer(type,cuda::confidence_bytes),
            [ledger,l=*lease](ggml_backend_buffer_t buffer){
                if(buffer)ggml_backend_buffer_free(buffer);
                ledger->Release(l,true);
            });
        if(!scratch||ggml_backend_buffer_get_type(scratch.get())!=type||
            ggml_backend_buffer_get_size(scratch.get())!=cuda::confidence_bytes)
            throw std::runtime_error("CUDA confidence storage");
        b.device_confidence=[s,scratch,type](const ggml_tensor * logits,double & entropy,double & margin){
            if(!llama_hl_is_owner(s->backend)||!logits||logits->type!=GGML_TYPE_F32||
               !logits->buffer||ggml_backend_buffer_get_type(logits->buffer)!=type||
               !ggml_is_contiguous(logits)||ggml_nelements(logits)>INT32_MAX)return false;
            return cuda::Confidence(static_cast<const float *>(logits->data),int(ggml_nelements(logits)),
                                    ggml_backend_buffer_get_base(scratch.get()),entropy,margin);
        };
    }
    if(!secondary&&memory->discrete&&o.native_storage&&o.native_tail){
        auto type=ggml_backend_dev_buffer_type(dev);
        cuda::Planes planes{};
        for(size_t i=0;i<s->planes.size();++i){
            auto & p=s->planes[i];
            for(auto * t:{p.k,p.v})
                if(t->type!=GGML_TYPE_F16||t->ne[0]!=2048||t->ne[1]!=o.capacity||!ggml_is_contiguous(t)||
                   !t->data||!t->buffer||ggml_backend_buffer_get_type(t->buffer)!=type)
                    throw std::runtime_error("CUDA native KV layout");
            planes.row[2*i]=static_cast<uint16_t *>(p.k->data);
            planes.row[2*i+1]=static_cast<uint16_t *>(p.v->data);
        }
        b.native_tail=[s,planes](unsigned p,unsigned depth){
            return llama_hl_is_owner(s->backend)&&p<s->options.capacity&&cuda::FillTail(planes,p,depth);
        };
    }
    if(!secondary&&o.native_storage){
        b.native_storage=[s,pool,memory,floor=uint64_t(o.policy.mem_floor_mib)*MiB](unsigned begin,unsigned end)
                ->NativeKvSpan{
            if(!llama_hl_is_owner(s->backend)||begin>=end||end>s->options.capacity)return {};
            const auto host=ReadAvailableMemory();
            if(!host.mem_known||host.mem_available<floor||!memory->refresh())return {};
            memory->host->ObserveMemAvailable(host.mem_available);
            if(memory->host->urgent())return {};
            const size_t words=size_t(end-begin)*2048;
            auto dst=pool->Acquire(words*2*s->planes.size());
            if(!dst)return {};
            for(size_t i=0;i<s->planes.size();++i){
                const auto & p=s->planes[i];
                auto * out=dst.get()+2*i*words;
                ggml_backend_tensor_get_async(s->backend,p.k,out,size_t(begin)*4096,2*words);
                ggml_backend_tensor_get_async(s->backend,p.v,out+words,size_t(begin)*4096,2*words);
            }
            if(!s->fence())return {};
            return {std::move(dst),words*2*s->planes.size()};
        };
    }
    b.transfer=[](TransferDirection,TransportMode mode,const GraphRequest &){return mode==TransportMode::STAGING_COPY;};
    b.producer_fence=[s]{return s->fence();};
    b.prepare_workspace=[s,memory,sink=o.telemetry,secondary,floor=uint64_t(o.policy.mem_floor_mib)*MiB]{
        const auto start=MonotonicMs();
        const auto host=ReadAvailableMemory();uint64_t free_bytes=0;
        const double host_ms=MonotonicMs()-start;
        double device_ms=0;
        if(host.mem_known)memory->host->ObserveMemAvailable(host.mem_available);
        const bool allowed=host.mem_known&&host.mem_available>=floor&&!memory->host->urgent()&&memory->refresh(&free_bytes,&device_ms)&&s->prepare_workspace();
        if(sink)sink->Emit("cuda_admission",MonotonicMs(),{{"allowed",allowed},{"role",secondary?"recovery":"foreground"},
            {"vram_query_ms",device_ms},{"host_query_ms",host_ms},
            {"vram_free_bytes",double(free_bytes)},{"host_available_bytes",double(host.mem_available)},
            {"vram_reserved_bytes",double(memory->ledger->reserved())},{"vram_peak_bytes",double(memory->ledger->peak())}});
        return allowed;
    };
    b.reconcile_workspace=[s]{return s->reconcile_workspace();};
    b.reset=[s](uint64_t){return s->fence();};b.release_workspace=[s]{s->release_workspace();};b.shutdown=[s]{s->close();};
    return b;
}
}
DeviceBackendPair CudaDeviceFactory::CreatePair() const {
    auto residency=std::make_shared<CudaResidency>();residency->host=host_memory_;const auto o=options_;
    return {std::make_unique<LlamaCppAdapter>(MakeLlamaDeviceHooks([o,residency]{return binding(o,residency,false);}),false,ReferenceDomain::CUDA),
            std::make_unique<LlamaCppAdapter>(MakeLlamaDeviceHooks([o,residency]{return binding(o,residency,true);}),true,ReferenceDomain::CUDA,true)};
}
#elif defined(HETEROLOOP_LLAMA)
DeviceBackendPair CudaDeviceFactory::CreatePair() const {throw std::runtime_error("rebuild with HETEROLOOP_CUDA=ON");}
#endif
}
