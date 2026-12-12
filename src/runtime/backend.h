#pragma once
#include "runtime/types.h"
#include <thread>
#include <functional>

namespace heteroloop {
// Only HtpOwner/AdrenoWorker can bind or invoke a backend. Applications cannot submit directly.
class HtpOwner;
class AdrenoWorker;
class DeviceAdmission;
class ExecutionBackend {
public:
    explicit ExecutionBackend(ReferenceDomain domain=ReferenceDomain::HEXAGON,bool native_reference=true):domain_(domain),native_reference_(native_reference){}
    virtual ~ExecutionBackend() = default;
    ReferenceDomain reference_domain() const {return domain_;}
    bool produces_reference() const {return native_reference_;}
    virtual ModelLayout layout() const {return {};}
    void ConfigureAdmission(std::shared_ptr<DeviceAdmission> admission,std::string backend) {
        if(!admission||admission_)throw std::logic_error("device admission is mandatory and can only be configured once");
        admission_=std::move(admission);admission_backend_=std::move(backend);
    }
protected:
    StagedResult ExecuteAdmitted(const GraphRequest &,const std::function<bool()> & cancelled,StagedResult * previous=nullptr);
    virtual void BindOwner(std::thread::id id) = 0;
    // Synchronous device boundary: all submitted work must be drained before
    // returning or unwinding, including failure paths. Visibility is a separate
    // publication condition; cancellation never implies mid-kernel preemption.
    virtual StagedResult Execute(const GraphRequest &) = 0;
    virtual StagedResult ExecuteWithPrevious(const GraphRequest &,StagedResult &){
        throw std::logic_error("paired CUDA execution unsupported");
    }
    // Called on the reference worker, immediately before admission. The
    // backend must also verify every stamp at the actual import boundary.
    virtual std::vector<uint8_t> ResidentRows(const GraphRequest &){return {};}
    virtual NativeKvExport NativeStorage(){return {};}
    virtual NativeKvTail NativeTail(){return {};}
    virtual bool Reset(uint64_t generation) = 0;
    virtual void ReleaseWorkspace() = 0;
    virtual void Shutdown() = 0;
    friend class HtpOwner;
    friend class AdrenoWorker;
private:
    ReferenceDomain domain_;bool native_reference_;
    std::shared_ptr<DeviceAdmission> admission_;
    std::string admission_backend_;
};
// Legacy field names describe submission roles: primary/reference and secondary
// recovery. CUDA maps both roles to one physical GPU, with separate handles/KV.
struct DeviceBackendPair {std::unique_ptr<ExecutionBackend> htp,gpu;};
} // namespace heteroloop
