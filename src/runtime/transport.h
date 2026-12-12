#pragma once
#include "runtime/types.h"
#include <functional>

namespace heteroloop {
enum class TransferDirection { HTP_TO_GPU_PREFIX_MIRROR, GPU_TO_HTP_WRITEBACK };
enum class TransportMode { DMABUF_ZERO_COPY, STAGING_COPY };
class AsymmetricTransport {
public:
    static TransportMode Select(TransferDirection dir, size_t bytes, bool verified_dmabuf = true,const PolicyConfig & policy={});
    // Called only after the actual producer event and applicable cache sync have completed.
    static bool PublishVisible(StagedResult &, const std::function<bool()> & producer_fence);
};
struct PolicyGuard {
    static bool AllowOpenCL(unsigned length, unsigned bits) { return !(bits==4 && length>=2048); }
    static bool AllowBatch(unsigned batch, QoS qos, bool idle, bool experimental_b8,bool probe_known=false);
};
} // namespace heteroloop
