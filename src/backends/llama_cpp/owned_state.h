#pragma once
// Shared by Android and CUDA: identical model placement, FP16 planes, frozen
// snapshot import, workspace reconciliation, fencing and teardown.
#include "backends/llama_cpp/device_backend.h"
#include "backends/llama_cpp/plane_residency.h"
#include "runtime/memory_ledger.h"
#include "ggml-alloc.h"
#include <filesystem>
#include <set>
#include <sstream>

namespace heteroloop {
struct OwnedLlamaOptions {
    std::string model;
    unsigned capacity=512;
    uint64_t workspace_bytes=512*MiB,driver_private_bytes=256*MiB;
};
inline std::string buffer_id(ggml_backend_buffer_t);
struct OwnedLlamaState {
    OwnedLlamaOptions options;std::shared_ptr<PhysicalMemoryLedger> ledger;
    llama_model * model=nullptr;ggml_backend_t backend=nullptr;
    ggml_context * ctx=nullptr;ggml_backend_buffer_t planes_buffer=nullptr;
    std::array<llama_hl_plane,96> planes{};std::vector<MemoryLease> leases,workspace_leases;
    std::string workspace_id;
    void reserve(const std::string & id,uint64_t bytes){auto l=ledger->Reserve(id,bytes);if(!l)throw std::runtime_error("RESOURCE_EXHAUSTED: "+id);leases.push_back(*l);}
    bool fence(){if(!backend)return false;ggml_backend_synchronize(backend);return true;}
    PlaneResidency residency;
    bool import(const GraphRequest & r,bool incremental=false) {
        if(incremental)residency.Begin(r);
        if(r.read_set.empty())return true;
        if(incremental&&!r.SnapshotSize()){
            for(const auto & s:r.read_set)if(!residency.Hit(s))return false;
            return true;
        }
        if(r.SnapshotSize()!=r.read_set.size())return false;
        // Validate the complete transaction before touching private backend planes.
        for(size_t i=0;i<r.read_set.size();++i){
            const auto & stamp=r.read_set[i];
            if(r.snapshot_rows&&!r.snapshot_rows->at(i)){
                if(!incremental||!residency.Hit(stamp))return false;
                continue;
            }
            const auto & s=r.SnapshotAt(i);
            if(s.position>=options.capacity||s.position>=r.snapshot.slots.size()||s.round<1||s.round>4||
               s.data.size()!=24*4096||s.position!=stamp.position||s.round!=stamp.round||
               r.snapshot.slots[s.position][s.round-1].version!=stamp.version)return false;
        }
        for(size_t i=0;i<r.read_set.size();++i){
            const auto & stamp=r.read_set[i];
            if(incremental&&residency.Hit(stamp))continue;
            if(incremental)residency.Forget(stamp);
            const auto & s=r.SnapshotAt(i);
            for(unsigned layer=0;layer<24;++layer){
                auto * p=const_cast<uint16_t *>(s.data.data()+layer*4096);
                if(!llama_hl_slice_io(planes[(s.round-1)*24+layer],s.position,true,p,p+2048))return false;
            }
        }
        if(!fence())return false;
        if(incremental)residency.Fenced(r);
        return true;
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
    ~OwnedLlamaState(){close();}
};
inline std::string buffer_id(ggml_backend_buffer_t b) {
    // A backend allocation handle is a physical identity within this process.
    // It does not assert Scheme B or merge distinct OpenCL/HTP allocations.
    std::ostringstream out;out<<"ggml.buffer:"<<static_cast<void *>(b);return out.str();
}

inline std::shared_ptr<OwnedLlamaState> CreateOwnedLlamaState(const OwnedLlamaOptions & o,
    std::shared_ptr<PhysicalMemoryLedger> ledger,const std::string & prefix,ggml_backend_dev_t dev) {
    auto s=std::make_shared<OwnedLlamaState>();s->options=o;s->ledger=std::move(ledger);
    const auto file=std::filesystem::u8path(o.model);
    const auto size=std::filesystem::file_size(file);const auto modified=std::filesystem::last_write_time(file);
    // Conservative admission before loader allocations; reconcile to actual handles below.
    s->reserve(prefix+".load.envelope",size*3);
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
    s->reserve(prefix+".driver.private",o.driver_private_bytes);
    s->workspace_id=prefix+".workspace.unallocated";
    if(!s->prepare_workspace())throw std::runtime_error("workspace admission failed");
    s->reserve(prefix+".planes.pending",PhysicalMemoryLedger::KVBytes(o.capacity)+192*4096);
    s->ctx=ggml_init({ggml_tensor_overhead()*192,nullptr,true});if(!s->ctx)throw std::bad_alloc();
    for(auto & p:s->planes){p.k=ggml_new_tensor_2d(s->ctx,GGML_TYPE_F16,2048,o.capacity);p.v=ggml_new_tensor_2d(s->ctx,GGML_TYPE_F16,2048,o.capacity);}
    s->planes_buffer=ggml_backend_alloc_ctx_tensors(s->ctx,s->backend);if(!s->planes_buffer)throw std::bad_alloc();
    const auto plane_bytes=ggml_backend_buffer_get_size(s->planes_buffer);
    if(plane_bytes>PhysicalMemoryLedger::KVBytes(o.capacity)+192*4096)throw std::runtime_error("backend plane padding exceeds admission envelope");
    std::set<ggml_backend_buffer_t> plane_buffers;
    for(const auto & plane:s->planes){plane_buffers.insert(plane.k->buffer);plane_buffers.insert(plane.v->buffer);}
    std::vector<std::pair<std::string,uint64_t>> actual_planes;
    for(auto buffer:plane_buffers){if(!buffer)throw std::runtime_error("plane buffer identity missing");actual_planes.emplace_back(buffer_id(buffer),ggml_backend_buffer_get_size(buffer));}
    auto plane_leases=s->ledger->Reconcile({s->leases.back()},actual_planes);
    if(!plane_leases)throw std::runtime_error("KV residency reconciliation failed");
    s->leases.pop_back();s->leases.insert(s->leases.end(),plane_leases->begin(),plane_leases->end());
    ggml_backend_buffer_clear(s->planes_buffer,0);
    return s;
}
} // namespace heteroloop
