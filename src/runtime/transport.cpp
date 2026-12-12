#include "runtime/transport.h"
#include <atomic>

namespace heteroloop {
TransportMode AsymmetricTransport::Select(TransferDirection d,size_t n,bool verified,const PolicyConfig & p) {
    if(p.transport_policy=="staging_only")return TransportMode::STAGING_COPY;
    if(p.transport_policy=="dmabuf_only") {
        if(!verified)throw std::runtime_error("dmabuf_only requires verified DMA-BUF support");
        return TransportMode::DMABUF_ZERO_COPY;
    }
    if(p.transport_policy!="asymmetric")throw std::invalid_argument("unknown transport policy");
    return d==TransferDirection::HTP_TO_GPU_PREFIX_MIRROR && n>=p.dmabuf_threshold_bytes && verified ? TransportMode::DMABUF_ZERO_COPY : TransportMode::STAGING_COPY;
}
bool AsymmetricTransport::PublishVisible(StagedResult & r,const std::function<bool()> & fence) {
    if(!fence()) { r.staging_visible=false; r.status=BackendStatus::SYNC_FAIL; return false; }
    std::atomic_thread_fence(std::memory_order_release); r.staging_visible=true; return true;
}
bool PolicyGuard::AllowBatch(unsigned b,QoS q,bool idle,bool b8,bool known) {
    if(q>=QoS::RED) return false;
    // No workload-specific YELLOW B4 qualification is installed.
    if(q==QoS::YELLOW)return b==1||(known&&b==2);
    if(b==8) return q==QoS::GREEN && idle && b8;
    return b==1 || b==2 || b==4;
}
} // namespace heteroloop
