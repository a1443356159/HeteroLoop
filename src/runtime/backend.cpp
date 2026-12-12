#include "runtime/backend.h"
#include "runtime/device_admission.h"
#include <chrono>

namespace heteroloop {
StagedResult ExecutionBackend::ExecuteAdmitted(const GraphRequest & r,const std::function<bool()> & cancelled,StagedResult * previous) {
    DeviceAdmissionResult admission;
    if(admission_){
        admission=admission_->Acquire(r,admission_backend_,cancelled);
        if(!admission.allowed){StagedResult x;x.request=r;x.status=admission.cancelled?BackendStatus::CANCELLED:BackendStatus::TIMEOUT;x.admission_wait_ms=admission.wait_ms;x.admission_probe_ms=admission.probe_ms;return x;}
    }
    if(cancelled&&cancelled()){StagedResult x;x.request=r;x.status=BackendStatus::CANCELLED;return x;}
    const auto start=std::chrono::steady_clock::now();
    auto x=previous?ExecuteWithPrevious(r,*previous):Execute(r);
    x.backend_wall_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    x.admission_wait_ms=admission.wait_ms;x.admission_probe_ms=admission.probe_ms;return x;
}
} // namespace heteroloop
