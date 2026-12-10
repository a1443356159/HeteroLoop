// Syntax fixture only. Driver ABI and private backend integration require NDK/device validation.
#include "ggml-opencl.h"
#include "ggml-backend-impl.h"
#include <string>
using cl_int=int;using cl_uint=unsigned;using cl_ulong=uint64_t;
using cl_mem_properties=intptr_t;
struct cl_mem_object;struct cl_device;struct cl_context_object;struct cl_queue;struct cl_event_object;struct cl_platform;
using cl_mem=cl_mem_object *;using cl_device_id=cl_device *;using cl_context=cl_context_object *;
using cl_command_queue=cl_queue *;using cl_event=cl_event_object *;using cl_platform_id=cl_platform *;
constexpr int CL_SUCCESS=0,CL_DEVICE_PLATFORM=0x1031,CL_DEVICE_EXTENSIONS=0x1030,CL_MEM_READ_WRITE=1;
extern "C" {
int dup(int);
int close(int);
cl_int clGetDeviceInfo(cl_device_id,cl_uint,size_t,void *,size_t *);
void * clGetExtensionFunctionAddressForPlatform(cl_platform_id,const char *);
cl_mem clCreateBufferWithProperties(cl_context,const cl_mem_properties *,uint64_t,size_t,void *,cl_int *);
cl_int clEnqueueCopyBuffer(cl_command_queue,cl_mem,cl_mem,size_t,size_t,size_t,cl_uint,const cl_event *,cl_event *);
cl_int clFinish(cl_command_queue);
cl_int clReleaseMemObject(cl_mem);
}
struct ggml_backend_opencl_context {cl_device_id device;cl_context context;cl_command_queue queue;};
struct ggml_tensor_extra_cl {cl_mem data_device;cl_ulong offset;size_t actual_size;};
#define HETEROLOOP_OPENCL_POSIX_FIXTURE 1
#define GGML_OPENCL_TARGET_VERSION 300
#include "heteroloop-opencl.inc"
