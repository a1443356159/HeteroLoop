#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
namespace heteroloop {
class DmaBufHeapTransport {
public:
    struct Buffer {
        void * data=nullptr;size_t bytes=0;int fd=-1;std::string physical_id;
        std::shared_ptr<void> lifetime;
        explicit operator bool() const {return data&&fd>=0&&lifetime;}
    };
    explicit DmaBufHeapTransport(std::string heap="/dev/dma_heap/qcom,system");
    ~DmaBufHeapTransport();
    Buffer Allocate(size_t bytes);
    bool Sync(const Buffer &,bool start,bool write);
    const std::string & error() const {return error_;}
    // Allocating a fd does not prove HTP/OpenCL mapping or cache coherency.
    bool verified() const {return verified_;}
    void RecordImportVerification(bool passed){verified_=passed;}
private:
    struct Api;std::shared_ptr<Api> api_;std::string heap_,error_;bool verified_=false;
};
}
