#include "platform/sm8850/asymmetric_transfer_driver.h"
namespace heteroloop {
AsymmetricTransferDriver::AsymmetricTransferDriver(Hooks h,std::shared_ptr<DmaBufHeapTransport> d):hooks_(std::move(h)),dma_(std::move(d)) {
    if(!hooks_.producer_fence||!hooks_.staging_import)throw std::invalid_argument("transfer hooks incomplete");
}
bool AsymmetricTransferDriver::verified() const {return dma_&&dma_->verified()&&bool(hooks_.dmabuf_import);}
bool AsymmetricTransferDriver::Transfer(TransferDirection d,TransportMode m,const GraphRequest & r) {
    error_.clear();
    if(!hooks_.producer_fence()){error_="producer fence failed";return false;}
    if(d==TransferDirection::GPU_TO_HTP_WRITEBACK){
        // llama_hl_run has read back FP16 into transaction staging; owner Commit
        // is the only authoritative writer. Never mutate HTP from this thread.
        if(m==TransportMode::DMABUF_ZERO_COPY){error_="DMA-BUF writeback not supported; use FP16 staging";return false;}
        return true;
    }
    if(m==TransportMode::DMABUF_ZERO_COPY){
        if(!verified()){error_="DMA-BUF heap/import not verified";return false;}
        if(hooks_.dmabuf_import(r,*dma_))return true;
        if(r.transport_policy=="dmabuf_only"){error_="forced DMA-BUF import failed";return false;}
    }
    if(!hooks_.staging_import(r)){error_="snapshot staging import failed";return false;}return true;
}
bool AsymmetricTransferDriver::Publish(StagedResult & s){return AsymmetricTransport::PublishVisible(s,hooks_.producer_fence);}
}
