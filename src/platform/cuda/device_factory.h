#pragma once
#include "runtime/backend.h"
#include "runtime/memory_ledger.h"
#include "telemetry/emitter.h"

namespace heteroloop {
struct CudaOptions {
    std::string model;
    unsigned capacity=512,device=0;
    uint64_t workspace_bytes=512*MiB,driver_private_bytes=256*MiB,vram_floor_bytes=512*MiB;
    PolicyConfig policy;
    TelemetryEmitter * telemetry=nullptr;
    bool native_storage=true;
    // Independent profiling controls. Both probe implementations check live
    // device memory for every graph and enforce the same minimum.
    bool direct_probe=true,native_tail=true,device_confidence=true;
    void Validate() const;
};
class CudaDeviceFactory {
public:
    CudaDeviceFactory(CudaOptions,std::shared_ptr<PhysicalMemoryLedger> host_memory);
#ifdef HETEROLOOP_LLAMA
    DeviceBackendPair CreatePair() const;
#endif
private:
    CudaOptions options_;
    std::shared_ptr<PhysicalMemoryLedger> host_memory_;
};
}
