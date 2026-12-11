#include "platform/sm8850/device_factory.h"
#include "platform/android/probes.h"
#include <filesystem>
#include <sstream>
#include <fstream>
#include <set>
#include <cstdlib>
#include <cstring>
#include <cmath>
#if defined(HETEROLOOP_LLAMA) && defined(HETEROLOOP_SM8850_BACKENDS)
#include "backends/llama_cpp/owned_state.h"
#include "ggml-hexagon.h"
#include "ggml-opencl.h"
#endif
namespace heteroloop {
void Sm8850Options::Validate() const {
    policy.Validate();if(model.empty()||cl_cache.empty()||!capacity||capacity>2048||capacity%32||!workspace_bytes||!driver_private_bytes)throw std::invalid_argument("SM8850 requires model/cache, 32-aligned capacity <=2048 and workspace/driver envelopes");
    if(policy.allow_calibrated_gpu_strict)throw std::invalid_argument("SM8850 GPU Strict numerical contract is not calibrated in this deployment");
}
uint64_t Sm8850Options::plane_bytes() const {return PhysicalMemoryLedger::KVBytes(capacity);}
Sm8850DeviceFactory::Sm8850DeviceFactory(Sm8850Options o,std::shared_ptr<PhysicalMemoryLedger> l):options_(std::move(o)),ledger_(std::move(l)){options_.Validate();if(!ledger_)throw std::invalid_argument("device ledger required");}
WeightAuditReport Sm8850DeviceFactory::AuditWeights() {
    // Inspected ggml APIs expose independent layouts, but no read-only contract
    // proving dual mapping, native-layout kernels or absence of hidden copies.
    std::array<WeightSharingAuditor::Query,4> checks;
    checks[0]=[]{return WeightAuditCheck{false,false,"ggml exposes allocation handles; no stable native repack/physical-handle ABI"};};
    checks[1]=[]{return WeightAuditCheck{false,false,"FP16 DMA-BUF prefix import does not prove shared weight mapping on HTP"};};
    checks[2]=[]{return WeightAuditCheck{true,false,"no OpenCL kernel for HTP-native Q4_0 repack layout is registered by this platform"};};
    checks[3]=[]{return WeightAuditCheck{false,false,"driver-internal weight copies require separate residency evidence"};};
    return WeightSharingAuditor::Inspect(checks);
}
#if defined(HETEROLOOP_LLAMA) && defined(HETEROLOOP_SM8850_BACKENDS)
namespace {
void set_environment(const char * key,const std::string & value) {
#ifdef _WIN32
    if(_putenv_s(key,value.c_str())!=0)throw std::runtime_error("environment setup failed");
#else
    if(setenv(key,value.c_str(),1)!=0)throw std::runtime_error("environment setup failed");
#endif
}
LlamaDeviceBindings make_binding(const Sm8850Options & o,std::shared_ptr<PhysicalMemoryLedger> ledger,bool gpu) {
    auto reg=gpu?ggml_backend_opencl_reg():ggml_backend_hexagon_reg();
    if(!reg||!ggml_backend_reg_dev_count(reg))throw std::runtime_error("SM8850 backend unavailable");
    auto dev=ggml_backend_reg_dev_get(reg,0);
    const std::string description=ggml_backend_dev_description(dev);
    if(gpu&&description.find("840")==std::string::npos)throw std::runtime_error("expected Adreno 840: "+description);
    auto s=CreateOwnedLlamaState({o.model,o.capacity,o.workspace_bytes,o.driver_private_bytes},std::move(ledger),gpu?"gpu":"htp",dev);
    llama_hl_geometry g;if(!llama_hl_model_geometry(*s->model,g))throw std::runtime_error("Ouro geometry");
    const auto weights=llama_hl_model_buffers(*s->model);
    const auto plane_bytes=ggml_backend_buffer_get_size(s->planes_buffer);
    auto dma=std::make_shared<DmaBufHeapTransport>();
    AsymmetricTransferDriver::Hooks hooks;
    auto * raw=s.get();hooks.producer_fence=[raw]{return raw->fence();};hooks.staging_import=[raw](const GraphRequest & r){return raw->import(r);};
    if(gpu){
        if(!o.admission)throw std::runtime_error("device admission missing during OpenCL self-check");
        GraphRequest init;init.id=0;
        if(!o.admission->Acquire(init,"opencl_init",{}).allowed)throw std::runtime_error("OpenCL self-check safety timeout");
        // Verify this process/driver/heap, rather than trusting a historical extension list.
        auto buffer=dma->Allocate(4096);
        auto * test_ctx=ggml_init({ggml_tensor_overhead(),nullptr,true});
        ggml_backend_buffer_t test_buffer=nullptr;bool verified=false;
        if(buffer&&test_ctx){
            auto * test=ggml_new_tensor_1d(test_ctx,GGML_TYPE_F16,2048);
            test_buffer=ggml_backend_alloc_ctx_tensors(test_ctx,s->backend);
            if(test_buffer&&dma->Sync(buffer,true,true)){
                auto * words=static_cast<uint16_t *>(buffer.data);
                for(unsigned i=0;i<2048;++i)words[i]=uint16_t(i^0x35a7);
                const size_t zero=0,n=4096;
                if(dma->Sync(buffer,false,true)&&ggml_backend_opencl_hl_import(s->backend,buffer.fd,buffer.bytes,&test,&zero,&zero,&n,1)){
                    std::vector<uint16_t> readback(2048);ggml_backend_tensor_get(test,readback.data(),0,n);
                    verified=true;for(unsigned i=0;i<2048;++i)if(readback[i]!=uint16_t(i^0x35a7))verified=false;
                }
            }
        }
        s->fence();
        if(test_buffer)ggml_backend_buffer_free(test_buffer);
        if(test_ctx)ggml_free(test_ctx);
        dma->RecordImportVerification(verified);
        hooks.dmabuf_import=[raw](const GraphRequest & r,DmaBufHeapTransport & transport){
            if(r.read_set.empty())return true;
            if(!r.snapshot_slices||r.snapshot_slices->size()!=r.read_set.size())return false;
            const size_t count=r.snapshot_slices->size();
            const uint64_t bytes=count*24*4096*sizeof(uint16_t);
            auto lease=raw->ledger->Reserve("dma.pending."+std::to_string(r.id),(bytes+4095)&~uint64_t(4095));if(!lease)return false;
            struct Release {std::shared_ptr<PhysicalMemoryLedger> ledger;MemoryLease lease;~Release(){ledger->Release(lease,true);}} release{raw->ledger,*lease};
            auto buffer=transport.Allocate(size_t(bytes));if(!buffer)return false;
            auto actual=raw->ledger->Reconcile({release.lease},{{buffer.physical_id,buffer.bytes}});if(!actual)return false;
            release.lease=actual->front();
            std::vector<ggml_tensor *> tensors;std::vector<size_t> src,dst,sizes;
            if(!transport.Sync(buffer,true,true))return false;
            auto * mapped=static_cast<unsigned char *>(buffer.data);size_t offset=0;
            for(const auto & slice:*r.snapshot_slices){
                if(slice.position>=raw->options.capacity||slice.round<1||slice.round>4||slice.data.size()!=24*4096){transport.Sync(buffer,false,true);return false;}
                for(unsigned layer=0;layer<24;++layer){
                    const auto & plane=raw->planes[(slice.round-1)*24+layer];
                    for(unsigned kv=0;kv<2;++kv){
                        std::memcpy(mapped+offset,slice.data.data()+layer*4096+kv*2048,4096);
                        tensors.push_back(kv?plane.v:plane.k);src.push_back(offset);dst.push_back(size_t(slice.position)*4096);sizes.push_back(4096);offset+=4096;
                    }
                }
            }
            if(!transport.Sync(buffer,false,true))return false;
            const bool imported=ggml_backend_opencl_hl_import(raw->backend,buffer.fd,buffer.bytes,tensors.data(),src.data(),dst.data(),sizes.data(),tensors.size());
            const bool completed=raw->fence();return imported&&completed;
        };
    }
    if(o.policy.transport_policy=="dmabuf_only"&&gpu&&!dma->verified())throw std::runtime_error("dmabuf_only: heap/OpenCL import verification failed: "+dma->error());
    auto transfer=std::make_shared<AsymmetricTransferDriver>(std::move(hooks),dma);
    if(o.telemetry) {
        uint64_t weight_bytes=0;
        for(auto buffer:weights)weight_bytes+=ggml_backend_buffer_get_size(buffer);
        o.telemetry->Emit("sm8850_backend",MonotonicMs(),{{"backend",gpu?"opencl":"hexagon"},
            {"description",description},{"physical_layers",int(g.physical_layers)},{"loop_count",int(g.loop_count)},
            {"hidden_dim",int(g.hidden_dim)},{"weights_bytes",double(weight_bytes)},
            {"kv_bytes",double(plane_bytes)},{"workspace_envelope_bytes",double(o.workspace_bytes)},
            {"driver_envelope_bytes",double(o.driver_private_bytes)},{"dmabuf_tested",gpu},
            {"dmabuf_verified",gpu&&dma->verified()},{"dmabuf_error",gpu?dma->error():std::string()},
            {"ledger_reserved_bytes",double(s->ledger->reserved())},{"ledger_peak_bytes",double(s->ledger->peak())}});
    }
    LlamaDeviceBindings b;b.model=s->model;b.backend=s->backend;b.planes=s->planes;
    b.gpu_worker=gpu;b.workspace_limit_bytes=o.workspace_bytes;b.graph_cache_enabled=o.policy.graph_cache_enabled;
    b.verified_dmabuf=transfer->verified();
    b.import_snapshot=[s,gpu](const GraphRequest & r){return gpu||s->import(r);}; // GPU transfer already imported the immutable snapshot
    b.transfer=[s,gpu,transfer](TransferDirection d,TransportMode m,const GraphRequest & r){return transfer->Transfer(d,gpu?m:TransportMode::STAGING_COPY,r);};
    b.producer_fence=[s]{return s->fence();};
    b.prepare_workspace=[s]{return s->prepare_workspace();};b.reconcile_workspace=[s]{return s->reconcile_workspace();};
    b.reset=[s](uint64_t){return s->fence();};
    b.release_workspace=[s]{s->release_workspace();};
    b.shutdown=[s]{s->close();};return b;
}
}
DeviceBackendPair Sm8850DeviceFactory::CreatePair() const {
    std::filesystem::create_directories(std::filesystem::u8path(options_.cl_cache));
    set_environment("GGML_OPENCL_KERNEL_CACHE_DIR",std::filesystem::absolute(std::filesystem::u8path(options_.cl_cache)).u8string());
    set_environment("GGML_HEXAGON_ARCH","81");
    auto o=options_;const auto l=ledger_;
    auto admission=MakeAndroidDeviceAdmission(uint64_t(o.policy.mem_floor_mib)*MiB,[sink=o.telemetry](const GraphRequest & r,const std::string & backend,const DeviceAdmissionResult & a){
        if(!sink)return;
        auto finite=[](double v){return std::isfinite(v)?Json(v):Json();};
        sink->Emit("device_admission",MonotonicMs(),{{"backend",backend},{"request_id",double(r.id)},
            {"begin",int(r.begin)},{"end",int(r.end)},{"r_begin",int(r.r_begin)},{"r_end",int(r.r_end)},
            {"allowed",a.allowed},{"reason",a.reason},{"wait_ms",a.wait_ms},{"probe_ms",a.probe_ms},
            {"blocked",int(a.blocked)},{"after_ms",a.after_ms},{"sample_ms",a.sample.timestamp_ms},{"battery",finite(a.sample.battery)},
            {"skin",finite(a.sample.skin)},{"max_nsp",finite(a.sample.nsp)},{"thermal_status",a.sample.status},
            {"mem_available",double(a.sample.mem_available)}});
    },o.thermal_monitor,uint64_t(o.policy.mem_reopen_mib)*MiB);
    o.admission=admission;
    DeviceBackendPair pair{std::make_unique<LlamaCppAdapter>(MakeLlamaDeviceHooks([o,l]{return make_binding(o,l,false);}),false),
                          std::make_unique<LlamaCppAdapter>(MakeLlamaDeviceHooks([o,l]{return make_binding(o,l,true);}),true)};
    pair.htp->ConfigureAdmission(admission,"hexagon");pair.gpu->ConfigureAdmission(admission,"opencl");return pair;
}
#elif defined(HETEROLOOP_LLAMA)
DeviceBackendPair Sm8850DeviceFactory::CreatePair() const {throw std::runtime_error("SM8850 requires linked Hexagon and OpenCL backends");}
#endif
}
