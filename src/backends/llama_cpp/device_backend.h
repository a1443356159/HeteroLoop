#pragma once
#include "backends/llama_cpp/adapter.h"
#include "runtime/transport.h"
#ifdef HETEROLOOP_LLAMA
#include "llama-heteroloop.h"

namespace heteroloop {
struct LlamaDeviceBindings {
    const llama_model * model=nullptr;
    ggml_backend_t backend=nullptr;
    std::array<llama_hl_plane,96> planes{};
    // Freeze/import authoritative prefix into this worker's private contiguous planes.
    std::function<bool(const GraphRequest &)> import_snapshot;
    std::function<void(const GraphRequest &)> remember_paired;
    std::function<std::vector<uint8_t>(const GraphRequest &)> resident;
    NativeKvExport native_storage;
    NativeKvTail native_tail;
    std::function<bool(const ggml_tensor *,double &,double &)> device_confidence;
    std::function<std::shared_ptr<uint16_t>(size_t)> transfer_storage;
    bool graph_cache_enabled=true,verified_dmabuf=false,gpu_worker=false;
    size_t workspace_limit_bytes=0;
    std::function<bool()> producer_fence;
    std::function<bool()> prepare_workspace,reconcile_workspace;
    // Deployment must implement/fence the selected physical transfer. No silent forced-policy fallback.
    std::function<bool(TransferDirection,TransportMode,const GraphRequest &)> transfer;
    std::function<bool(uint64_t)> reset;
    std::function<void()> release_workspace,shutdown;
};
// Factory and all driver initialization execute on the owning runtime thread.
LlamaCppHooks MakeLlamaDeviceHooks(std::function<LlamaDeviceBindings()> factory);
}
#endif
