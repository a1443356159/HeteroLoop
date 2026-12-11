#pragma once
#include "runtime/types.h"
#include <thread>

namespace heteroloop {
// Only HtpOwner/AdrenoWorker can bind or invoke a backend. Applications cannot submit directly.
class HtpOwner;
class AdrenoWorker;
class ExecutionBackend {
public:
    virtual ~ExecutionBackend() = default;
protected:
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
};
} // namespace heteroloop
