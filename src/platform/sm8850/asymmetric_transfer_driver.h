#pragma once
#include "runtime/transport.h"
#include "platform/sm8850/dmabuf_heap_transport.h"
#include <memory>
namespace heteroloop {
// The importer must validate fd extent/offset, import on the consumer's queue,
// and fence that queue before returning. No CPU fence can substitute for this.
class AsymmetricTransferDriver {
public:
    struct Hooks {
        std::function<bool()> producer_fence;
        std::function<bool(const GraphRequest &)> staging_import;
        std::function<bool(const GraphRequest &,DmaBufHeapTransport &)> dmabuf_import;
    };
    AsymmetricTransferDriver(Hooks hooks,std::shared_ptr<DmaBufHeapTransport> dma);
    bool Transfer(TransferDirection,TransportMode,const GraphRequest &);
    bool Publish(StagedResult &);
    bool verified() const;
    const std::string & error() const {return error_;}
private:
    Hooks hooks_;std::shared_ptr<DmaBufHeapTransport> dma_;std::string error_;
};
}
