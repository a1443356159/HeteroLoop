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
    bool graph_cache_enabled=true,verified_dmabuf=false;
    // Deployment must implement/fence the selected physical transfer. No silent forced-policy fallback.
    std::function<bool(TransferDirection,TransportMode,const GraphRequest &)> transfer;
    std::function<bool(uint64_t)> reset;
    std::function<void()> release_workspace,shutdown;
};
// Factory and all driver initialization execute on the owning runtime thread.
LlamaCppHooks MakeLlamaDeviceHooks(std::function<LlamaDeviceBindings()> factory);
}
#endif
