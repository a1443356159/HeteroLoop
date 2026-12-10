// Included by ggml-opencl.cpp after backend/tensor private types are defined.
// FP16 prefix mirror only; no quantized-weight interpretation or kernel changes.
#if (defined(__ANDROID__) || defined(__linux__)) && !defined(HETEROLOOP_OPENCL_POSIX_FIXTURE)
#include <unistd.h>
#endif
bool ggml_backend_opencl_hl_import(ggml_backend_t backend,int fd,size_t extent,
        ggml_tensor * const * tensors,const size_t * src_offsets,const size_t * dst_offsets,
        const size_t * sizes,size_t count) {
#if GGML_OPENCL_TARGET_VERSION >= 300 && (defined(__ANDROID__) || defined(__linux__) || defined(HETEROLOOP_OPENCL_POSIX_FIXTURE))
    if(!backend||!ggml_backend_is_opencl(backend)||fd<0||!extent||!count)return false;
    auto * ctx=static_cast<ggml_backend_opencl_context *>(backend->context);
    cl_platform_id platform=nullptr;
    if(clGetDeviceInfo(ctx->device,CL_DEVICE_PLATFORM,sizeof(platform),&platform,nullptr)!=CL_SUCCESS)return false;
    size_t length=0;
    if(clGetDeviceInfo(ctx->device,CL_DEVICE_EXTENSIONS,0,nullptr,&length)!=CL_SUCCESS)return false;
    std::string extensions(length,'\0');
    if(clGetDeviceInfo(ctx->device,CL_DEVICE_EXTENSIONS,length,extensions.data(),nullptr)!=CL_SUCCESS||
       extensions.find("cl_khr_external_memory_dma_buf")==std::string::npos)return false;
    using ExternalOp=cl_int (*)(cl_command_queue,cl_uint,const cl_mem *,cl_uint,const cl_event *,cl_event *);
    auto acquire=reinterpret_cast<ExternalOp>(clGetExtensionFunctionAddressForPlatform(platform,"clEnqueueAcquireExternalMemObjectsKHR"));
    auto release=reinterpret_cast<ExternalOp>(clGetExtensionFunctionAddressForPlatform(platform,"clEnqueueReleaseExternalMemObjectsKHR"));
    if(!acquire||!release)return false;
    for(size_t i=0;i<count;++i)if(!tensors[i]||tensors[i]->type!=GGML_TYPE_F16||!tensors[i]->extra||
        src_offsets[i]>extent||sizes[i]>extent-src_offsets[i]||dst_offsets[i]>ggml_nbytes(tensors[i])||sizes[i]>ggml_nbytes(tensors[i])-dst_offsets[i])return false;
    // Khronos cl_khr_external_memory + cl_khr_external_memory_dma_buf properties.
    // KHR import transfers fd ownership. Preserve the rpcmem/heap owner's fd.
    const int imported_fd=dup(fd);if(imported_fd<0)return false;
    const cl_mem_properties props[]={0x2067,cl_mem_properties(imported_fd),0x2051,reinterpret_cast<cl_mem_properties>(ctx->device),0,0};
    cl_int error=CL_SUCCESS;
    cl_mem imported=clCreateBufferWithProperties(ctx->context,props,CL_MEM_READ_WRITE,extent,nullptr,&error);
    if(error!=CL_SUCCESS||!imported){close(imported_fd);return false;}
    bool ok=acquire(ctx->queue,1,&imported,0,nullptr,nullptr)==CL_SUCCESS;
    if(ok){
        for(size_t i=0;i<count&&ok;++i){
            auto * extra=static_cast<ggml_tensor_extra_cl *>(tensors[i]->extra);
            ok=clEnqueueCopyBuffer(ctx->queue,imported,extra->data_device,src_offsets[i],
                size_t(extra->offset)+tensors[i]->view_offs+dst_offsets[i],sizes[i],0,nullptr,nullptr)==CL_SUCCESS;
        }
        // Release external ownership even if a copy failed. Fence before fd reuse/free.
        const bool released=release(ctx->queue,1,&imported,0,nullptr,nullptr)==CL_SUCCESS;
        ok=released&&ok;
    }
    const bool finished=clFinish(ctx->queue)==CL_SUCCESS;
    clReleaseMemObject(imported);return ok&&finished;
#else
    (void)backend;(void)fd;(void)extent;(void)tensors;(void)src_offsets;(void)dst_offsets;(void)sizes;(void)count;return false;
#endif
}
