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
#include "ggml-alloc.h"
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
std::string buffer_id(ggml_backend_buffer_t);
struct DeviceState {
    Sm8850Options options;std::shared_ptr<PhysicalMemoryLedger> ledger;
    llama_model * model=nullptr;ggml_backend_t backend=nullptr;
    ggml_context * ctx=nullptr;ggml_backend_buffer_t planes_buffer=nullptr;
    std::array<llama_hl_plane,96> planes{};std::vector<MemoryLease> leases,workspace_leases;
    std::string workspace_id;
    std::shared_ptr<AsymmetricTransferDriver> transfer;
    void reserve(const std::string & id,uint64_t bytes){auto l=ledger->Reserve(id,bytes);if(!l)throw std::runtime_error("RESOURCE_EXHAUSTED: "+id);leases.push_back(*l);}
    bool fence(){if(!backend)return false;ggml_backend_synchronize(backend);return true;}
    bool import(const GraphRequest & r) {
        if(r.read_set.empty())return true;
        if(!r.snapshot_slices||r.snapshot_slices->size()!=r.read_set.size())return false;
        // Validate the complete transaction before touching private backend planes.
        std::set<std::pair<unsigned,unsigned>> seen;
        for(const auto & s:*r.snapshot_slices){
            if(s.position>=options.capacity||s.round<1||s.round>4||s.data.size()!=24*4096||!seen.emplace(s.position,s.round).second)return false;
        }
        for(const auto & stamp:r.read_set)if(!seen.count({stamp.position,stamp.round}))return false;
        for(const auto & s:*r.snapshot_slices)for(unsigned layer=0;layer<24;++layer){
            auto * p=const_cast<uint16_t *>(s.data.data()+layer*4096);
            if(!llama_hl_slice_io(planes[(s.round-1)*24+layer],s.position,true,p,p+2048))return false;
        }
        return fence();
    }
    bool prepare_workspace(){
        if(!workspace_leases.empty())return true;
        auto l=ledger->Reserve(workspace_id,options.workspace_bytes);if(!l)return false;
        workspace_leases.push_back(*l);return true;
    }
    void release_workspace(){
        if(backend){ggml_backend_synchronize(backend);llama_hl_clear_cache(backend);}
        for(auto l:workspace_leases)ledger->Release(l,true);
        workspace_leases.clear();
    }
    bool reconcile_workspace(){
        if(!fence())return false;
        const auto buffers=llama_hl_workspace_buffers(backend);uint64_t used=0;
        for(auto b:buffers){const auto n=ggml_backend_buffer_get_size(b);if(n>options.workspace_bytes||used>options.workspace_bytes-n)return false;used+=n;}
        std::vector<std::pair<std::string,uint64_t>> actual;
        for(auto b:buffers)actual.emplace_back(buffer_id(b),ggml_backend_buffer_get_size(b));
        if(used<options.workspace_bytes)actual.emplace_back(workspace_id,options.workspace_bytes-used);
        auto replacement=ledger->Reconcile(workspace_leases,actual);
        if(!replacement)return false;
        workspace_leases=std::move(*replacement);return true;
    }
    void close() {
        release_workspace();
        if(planes_buffer){ggml_backend_buffer_free(planes_buffer);planes_buffer=nullptr;}
        if(ctx){ggml_free(ctx);ctx=nullptr;}
        if(model){llama_model_free(model);model=nullptr;}
        if(backend){ggml_backend_free(backend);backend=nullptr;}
        for(auto l:leases)ledger->Release(l,true);
        leases.clear();
    }
    ~DeviceState(){close();}
};
std::string buffer_id(ggml_backend_buffer_t b) {
    // A backend allocation handle is a physical identity within this process.
    // It does not assert Scheme B or merge distinct OpenCL/HTP allocations.
    std::ostringstream out;out<<"ggml.buffer:"<<static_cast<void *>(b);return out.str();
}
LlamaDeviceBindings make_binding(const Sm8850Options & o,std::shared_ptr<PhysicalMemoryLedger> ledger,bool gpu) {
    auto s=std::make_shared<DeviceState>();s->options=o;s->ledger=std::move(ledger);
    const auto file=std::filesystem::u8path(o.model);
    const auto size=std::filesystem::file_size(file);const auto modified=std::filesystem::last_write_time(file);
    // Conservative admission before loader allocations; reconcile to actual handles below.
    s->reserve(std::string(gpu?"gpu":"htp")+".load.envelope",size*3);
    auto reg=gpu?ggml_backend_opencl_reg():ggml_backend_hexagon_reg();
    if(!reg||!ggml_backend_reg_dev_count(reg))throw std::runtime_error("SM8850 backend unavailable");
    auto dev=ggml_backend_reg_dev_get(reg,0);
    const std::string description=ggml_backend_dev_description(dev);
    if(gpu&&description.find("840")==std::string::npos)throw std::runtime_error("expected Adreno 840: "+description);
    s->backend=ggml_backend_dev_init(dev,nullptr);if(!s->backend)throw std::runtime_error("backend initialization failed");
    auto params=llama_model_default_params();ggml_backend_dev_t devices[]={dev,nullptr};
    const llama_model_tensor_buft_override overrides[]={{".*",ggml_backend_dev_buffer_type(dev)},{nullptr,nullptr}};
    params.tensor_buft_overrides=overrides;
    params.devices=devices;params.n_gpu_layers=999;params.load_mode=LLAMA_LOAD_MODE_NONE;params.check_tensors=true;
    s->model=llama_model_load_from_file(o.model.c_str(),params);
    if(!s->model)throw std::runtime_error("Ouro GGUF load failed");
    if(size!=std::filesystem::file_size(file)||modified!=std::filesystem::last_write_time(file))throw std::runtime_error("GGUF changed while loading paired topology");
    llama_hl_geometry g;
    if(!llama_hl_model_geometry(*s->model,g)||g.physical_layers!=24||g.loop_count!=4||g.hidden_dim!=2048||g.bytes_per_token_round!=196608)throw std::runtime_error("Ouro geometry mismatch");
    const auto weights=llama_hl_model_buffers(*s->model);if(weights.empty())throw std::runtime_error("model weight buffers not exposed");
    std::vector<std::pair<std::string,uint64_t>> actual_weights;
    for(auto b:weights)actual_weights.emplace_back(buffer_id(b),ggml_backend_buffer_get_size(b));
    auto weight_leases=s->ledger->Reconcile({s->leases.back()},actual_weights);
    if(!weight_leases)throw std::runtime_error("weight residency reconciliation failed");
    s->leases.pop_back();s->leases.insert(s->leases.end(),weight_leases->begin(),weight_leases->end());
    // Opaque driver allocations and backend workspace have separate conservative
    // envelopes. They are never deduplicated with exposed weight handles.
    s->reserve(std::string(gpu?"gpu":"htp")+".driver.private",o.driver_private_bytes);
    s->workspace_id=std::string(gpu?"gpu":"htp")+".workspace.unallocated";
    if(!s->prepare_workspace())throw std::runtime_error("workspace admission failed");
    s->reserve(std::string(gpu?"gpu":"htp")+".planes.pending",o.plane_bytes()+192*4096);
    s->ctx=ggml_init({ggml_tensor_overhead()*192,nullptr,true});if(!s->ctx)throw std::bad_alloc();
    for(auto & p:s->planes){p.k=ggml_new_tensor_2d(s->ctx,GGML_TYPE_F16,2048,o.capacity);p.v=ggml_new_tensor_2d(s->ctx,GGML_TYPE_F16,2048,o.capacity);}
    s->planes_buffer=ggml_backend_alloc_ctx_tensors(s->ctx,s->backend);if(!s->planes_buffer)throw std::bad_alloc();
    const auto plane_bytes=ggml_backend_buffer_get_size(s->planes_buffer);
    if(plane_bytes>o.plane_bytes()+192*4096)throw std::runtime_error("backend plane padding exceeds admission envelope");
    std::set<ggml_backend_buffer_t> plane_buffers;
    for(const auto & plane:s->planes){plane_buffers.insert(plane.k->buffer);plane_buffers.insert(plane.v->buffer);}
    std::vector<std::pair<std::string,uint64_t>> actual_planes;
    for(auto buffer:plane_buffers){if(!buffer)throw std::runtime_error("plane buffer identity missing");actual_planes.emplace_back(buffer_id(buffer),ggml_backend_buffer_get_size(buffer));}
    auto plane_leases=s->ledger->Reconcile({s->leases.back()},actual_planes);
    if(!plane_leases)throw std::runtime_error("KV residency reconciliation failed");
    s->leases.pop_back();s->leases.insert(s->leases.end(),plane_leases->begin(),plane_leases->end());
    ggml_backend_buffer_clear(s->planes_buffer,0);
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
    s->transfer=std::make_shared<AsymmetricTransferDriver>(std::move(hooks),dma);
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
    b.verified_dmabuf=s->transfer->verified();
    b.import_snapshot=[s,gpu](const GraphRequest & r){return gpu||s->import(r);}; // GPU transfer already imported the immutable snapshot
    b.transfer=[s,gpu](TransferDirection d,TransportMode m,const GraphRequest & r){return s->transfer->Transfer(d,gpu?m:TransportMode::STAGING_COPY,r);};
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
