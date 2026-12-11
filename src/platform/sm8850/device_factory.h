#pragma once
#include "runtime/backend.h"
#include "runtime/memory_ledger.h"
#include "platform/sm8850/weight_sharing_auditor.h"
#include "telemetry/emitter.h"
#include <memory>
#ifdef HETEROLOOP_LLAMA
#include "backends/llama_cpp/device_backend.h"
#include "platform/sm8850/asymmetric_transfer_driver.h"
#endif
namespace heteroloop {
class ThermalMonitor;
struct Sm8850Options {
    std::string model,cl_cache=".cl_cache";
    unsigned capacity=2048;
    uint64_t workspace_bytes=512*MiB,driver_private_bytes=256*MiB;
    PolicyConfig policy;
    TelemetryEmitter * telemetry=nullptr; // must outlive the paired owner threads
    std::shared_ptr<ThermalMonitor> thermal_monitor;
    std::shared_ptr<DeviceAdmission> admission;
    void Validate() const;
    uint64_t plane_bytes() const;
};
struct DeviceBackendPair {std::unique_ptr<ExecutionBackend> htp,gpu;};
class Sm8850DeviceFactory {
public:
    Sm8850DeviceFactory(Sm8850Options,std::shared_ptr<PhysicalMemoryLedger>);
    static WeightAuditReport AuditWeights();
#ifdef HETEROLOOP_LLAMA
    // No driver initialization here. Factories are invoked by HtpOwner/GpuWorker.
    DeviceBackendPair CreatePair() const;
#endif
private:
    Sm8850Options options_;std::shared_ptr<PhysicalMemoryLedger> ledger_;
};
}
