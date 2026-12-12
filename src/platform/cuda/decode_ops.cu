#include "decode_ops.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>

namespace heteroloop::cuda {
bool SingleDiscreteDevice(){
    int n=0,integrated=1;
    return !std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") &&
           cudaGetDeviceCount(&n)==cudaSuccess && n==1 &&
           cudaDeviceGetAttribute(&integrated,cudaDevAttrIntegrated,0)==cudaSuccess && !integrated;
}
bool LiveMemory(size_t & available,size_t & total){
    // Never cache free memory. The context is the sole visible GPU.
    return cudaMemGetInfo(&available,&total)==cudaSuccess && total && available<=total;
}
namespace {
// One block for each logical (layer, K/V) plane. Pass the pointer table by
// value so neither a host staging buffer nor a plane-layout assumption is needed.
__global__ void fill_tail(Planes planes,unsigned position,unsigned depth){
    const auto column=blockIdx.x;
    const auto offset=size_t(position)*2048;
    const auto * src=planes.row[(depth-1)*48+column]+offset;
    for(unsigned i=threadIdx.x;i<2048;i+=blockDim.x){
        const auto x=src[i];
        for(unsigned q=depth;q<4;++q)planes.row[q*48+column][offset+i]=x;
    }
}
struct Stats {double first,second,sum,weighted;};
constexpr unsigned threads=256,blocks=64;
static_assert(sizeof(Stats)*blocks==confidence_bytes);
__device__ void insert(Stats & s,double x){
    if(x>s.first){s.second=s.first;s.first=x;}
    else if(x>s.second)s.second=x;  // preserve equal maxima
}
__device__ void reduce_top(Stats * buf,unsigned i){
    for(unsigned skip=threads/2;skip;skip/=2){
        __syncthreads();
        if(i<skip){insert(buf[i],buf[i+skip].first);insert(buf[i],buf[i+skip].second);}
    }
    __syncthreads();
}
__device__ void reduce_sums(Stats * buf,unsigned i){
    for(unsigned skip=threads/2;skip;skip/=2){
        __syncthreads();
        if(i<skip){buf[i].sum+=buf[i+skip].sum;buf[i].weighted+=buf[i+skip].weighted;}
    }
    __syncthreads();
}
// Each block normalizes by its own maximum. Merge the two moments in
// global-max coordinates in a deterministic second reduction.
template<bool merge> __global__ void statistics(const float * logits,int n,Stats * scratch){
    __shared__ Stats buf[threads];
    const unsigned i=threadIdx.x;
    const int first=int(blockIdx.x*threads+i);
    Stats local={-INFINITY,-INFINITY,0,0};
    if constexpr(merge){
        if(i<blocks)local=scratch[i];
    }else{
        for(int p=first;p<n;p+=int(threads*blocks))insert(local,logits[p]);
    }
    buf[i]=local;
    reduce_top(buf,i);
    const double maximum=buf[0].first;
    double sum=0,weighted=0;
    if constexpr(merge){
        if(local.sum>0){
            const double d=local.first-maximum,scale=exp(d);
            sum=local.sum*scale;
            weighted=(local.weighted+d*local.sum)*scale;
        }
    }else{
        for(int p=first;p<n;p+=int(threads*blocks)){
            const double d=double(logits[p])-maximum,e=exp(d);
            sum+=e;weighted+=e*d;
        }
    }
    buf[i].sum=sum;buf[i].weighted=weighted;
    reduce_sums(buf,i);
    if(!i)scratch[blockIdx.x]=buf[0];
}
bool done(){
    const auto launch=cudaGetLastError();
    return cudaStreamSynchronize(cudaStreamPerThread)==cudaSuccess && launch==cudaSuccess;
}
}
bool FillTail(const Planes & planes,unsigned position,unsigned depth){
    if(depth<2||depth>=4)return false;
    fill_tail<<<48,256,0,cudaStreamPerThread>>>(planes,position,depth);
    return done();
}
bool Confidence(const float * logits,int count,void * storage,double & entropy,double & margin){
    if(!logits||!storage||count<2)return false;
    auto * scratch=static_cast<Stats *>(storage);
    statistics<false><<<blocks,threads,0,cudaStreamPerThread>>>(logits,count,scratch);
    if(cudaPeekAtLastError()!=cudaSuccess){done();return false;}
    statistics<true><<<1,threads,0,cudaStreamPerThread>>>(logits,count,scratch);
    Stats stats{};
    const auto copy=cudaMemcpyAsync(&stats,scratch,sizeof(stats),cudaMemcpyDeviceToHost,cudaStreamPerThread);
    if(!done()||copy!=cudaSuccess||!(stats.sum>0))return false;
    entropy=std::log(stats.sum)-stats.weighted/stats.sum;
    margin=stats.first-stats.second;
    return std::isfinite(entropy)&&std::isfinite(margin);
}
}
