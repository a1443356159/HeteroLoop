#include "runtime/transport.h"
#include <atomic>

namespace heteroloop {
TransportMode AsymmetricTransport::Select(TransferDirection d,size_t n,bool verified) {
    return d==TransferDirection::HTP_TO_GPU_PREFIX_MIRROR && n>=2*MiB && verified ? TransportMode::DMABUF_ZERO_COPY : TransportMode::STAGING_COPY;
}
bool AsymmetricTransport::PublishVisible(StagedResult & r,const std::function<bool()> & fence) {
    if(!fence()) { r.staging_visible=false; r.status=BackendStatus::SYNC_FAIL; return false; }
    std::atomic_thread_fence(std::memory_order_release); r.staging_visible=true; return true;
}
bool PolicyGuard::AllowBatch(unsigned b,QoS q,bool idle,bool b8) {
    if(q>=QoS::RED) return false;
    if(b==8) return q==QoS::GREEN && idle && b8;
    return b==1 || b==2 || (b==4 && q==QoS::GREEN);
}
} // namespace heteroloop
