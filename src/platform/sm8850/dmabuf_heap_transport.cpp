#include "platform/sm8850/dmabuf_heap_transport.h"
#include <limits>
#include <fstream>
#include <sstream>
#ifdef __ANDROID__
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#endif
namespace heteroloop {
struct DmaBufHeapTransport::Api {
#ifdef __ANDROID__
    void * library=nullptr;
    void * (*alloc)(int,unsigned,int)=nullptr;
    int (*to_fd)(void *)=nullptr;void (*free)(void *)=nullptr;
    ~Api(){if(library)dlclose(library);}
#endif
};
DmaBufHeapTransport::DmaBufHeapTransport(std::string heap):api_(std::make_shared<Api>()),heap_(std::move(heap)){}
DmaBufHeapTransport::~DmaBufHeapTransport()=default;
DmaBufHeapTransport::Buffer DmaBufHeapTransport::Allocate(size_t bytes) {
    if(!bytes||bytes>size_t(std::numeric_limits<int>::max()-4095)){error_="DMA-BUF allocation bounds";return {};}
#ifdef __ANDROID__
    if(!api_->library){
        api_->library=dlopen("libcdsprpc.so",RTLD_NOW|RTLD_LOCAL);
        if(api_->library){
            api_->alloc=reinterpret_cast<decltype(api_->alloc)>(dlsym(api_->library,"rpcmem_alloc"));
            api_->to_fd=reinterpret_cast<decltype(api_->to_fd)>(dlsym(api_->library,"rpcmem_to_fd"));
            api_->free=reinterpret_cast<decltype(api_->free)>(dlsym(api_->library,"rpcmem_free"));
        }
    }
    const size_t aligned=(bytes+4095)&~size_t(4095);
    void * data=nullptr;int fd=-1;std::shared_ptr<void> lifetime;
    if(api_->alloc&&api_->to_fd&&api_->free){
        data=api_->alloc(25,1,int(aligned)); // RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS
        if(data){fd=api_->to_fd(data);auto api=api_;lifetime=std::shared_ptr<void>(data,[api](void * p){api->free(p);});}
    }
    if(fd<0){
        lifetime.reset();data=nullptr;
        const int heap=open(heap_.c_str(),O_RDONLY|O_CLOEXEC);
        if(heap<0){error_=std::string("dma heap: ")+std::strerror(errno);return {};}
        struct HeapAllocation {uint64_t len;uint32_t fd,fd_flags;uint64_t heap_flags;} a{aligned,0,O_RDWR|O_CLOEXEC,0};
        const auto request=_IOWR('H',0,HeapAllocation);
        const int result=ioctl(heap,request,&a);close(heap);
        if(result<0){error_=std::string("DMA_HEAP_IOCTL_ALLOC: ")+std::strerror(errno);return {};}
        fd=int(a.fd);data=mmap(nullptr,aligned,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
        if(data==MAP_FAILED){close(fd);error_="dma heap mmap failed";return {};}
        lifetime=std::shared_ptr<void>(data,[fd,aligned](void * p){munmap(p,aligned);close(fd);});
    }
    struct stat info{};
    if(fstat(fd,&info)!=0){error_="DMA-BUF fstat failed";return {};}
    const auto extent=lseek(fd,0,SEEK_END);
    if(extent<0||uint64_t(extent)<aligned){error_="DMA-BUF extent cannot be verified";return {};}
    bool mapping_known=false;std::ifstream maps("/proc/self/maps");std::string line;
    while(std::getline(maps,line)){
        std::istringstream row(line);std::string range,permissions,offset;
        if(!(row>>range>>permissions>>offset))continue;
        const auto dash=range.find('-');if(dash==std::string::npos)continue;
        try{
            const auto first=std::stoull(range.substr(0,dash),nullptr,16),last=std::stoull(range.substr(dash+1),nullptr,16);
            const auto ptr=reinterpret_cast<uintptr_t>(data);
            if(ptr>=first&&ptr<last){mapping_known=std::stoull(offset,nullptr,16)+ptr-first==0&&last-ptr>=aligned;break;}
        }catch(const std::exception &){}
    }
    if(!mapping_known){error_="DMA-BUF pointer offset/extent is unverified";return {};}
    error_.clear();return {data,aligned,fd,"dmabuf:"+std::to_string(info.st_dev)+":"+std::to_string(info.st_ino),std::move(lifetime)};
#else
    (void)bytes;error_="DMA-BUF/rpcmem unavailable on non-Android host";return {};
#endif
}
bool DmaBufHeapTransport::Sync(const Buffer & b,bool start,bool write) {
#ifdef __ANDROID__
    if(!b){error_="invalid DMA-BUF";return false;}
    struct DmaSync {uint64_t flags;} sync{uint64_t(write?2:1)|uint64_t(start?0:4)};
    if(ioctl(b.fd,_IOW('b',0,DmaSync),&sync)<0){error_=std::string("DMA_BUF_IOCTL_SYNC: ")+std::strerror(errno);return false;}
    return true;
#else
    (void)b;(void)start;(void)write;error_="DMA_BUF_IOCTL_SYNC unavailable on host";return false;
#endif
}
}
