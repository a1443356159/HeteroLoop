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
    virtual ~ExecutionBackend() = default;
    void ConfigureAdmission(std::shared_ptr<DeviceAdmission> admission,std::string backend) {
        if(!admission||admission_)throw std::logic_error("device admission is mandatory and can only be configured once");
        admission_=std::move(admission);admission_backend_=std::move(backend);
    }
protected:
    StagedResult ExecuteAdmitted(const GraphRequest &,const std::function<bool()> & cancelled);
    virtual void BindOwner(std::thread::id id) = 0;
    // Synchronous device boundary: all submitted work must be drained before
    // returning or unwinding, including failure paths. Visibility is a separate
    // publication condition; cancellation never implies mid-kernel preemption.
    virtual StagedResult Execute(const GraphRequest &) = 0;
    virtual bool Reset(uint64_t generation) = 0;
    virtual void ReleaseWorkspace() = 0;
    virtual void Shutdown() = 0;
    friend class HtpOwner;
    friend class AdrenoWorker;
private:
    std::shared_ptr<DeviceAdmission> admission_;
    std::string admission_backend_;
};
} // namespace heteroloop
