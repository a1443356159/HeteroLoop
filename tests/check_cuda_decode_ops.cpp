// Standalone CUDA check. Run only on an admitted, exclusive device.
// This deliberately does not register a GPU-consuming test with host CTest.
#include "platform/cuda/decode_ops.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <vector>

namespace {
namespace ops=heteroloop::cuda;
void check(bool ok){if(!ok)throw std::runtime_error("CUDA decode check failed");}
void call(cudaError_t code){if(code!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(code));}
struct Buffer {
    void * data=nullptr;
    explicit Buffer(size_t n){call(cudaMalloc(&data,n));}
    ~Buffer(){cudaFree(data);}
    Buffer(const Buffer &)=delete;
    Buffer & operator=(const Buffer &)=delete;
};
void test_tail(){
    constexpr size_t width=2048,capacity=7,stride=width*capacity,planes=4*48;
    std::vector<uint16_t> input(planes*stride);
    for(size_t i=0;i<input.size();++i)input[i]=uint16_t(i*193+i/stride*137+i/width);
    const size_t bytes=input.size()*sizeof(uint16_t);
    Buffer device(bytes);
    ops::Planes table{};
    for(unsigned i=0;i<planes;++i)table.row[i]=static_cast<uint16_t *>(device.data)+i*stride;
    for(unsigned depth:{2u,3u})for(unsigned p:{0u,3u,6u}){
        auto expected=input;
        auto output=input;
        for(unsigned q=depth;q<4;++q)for(unsigned col=0;col<48;++col){
            const auto source=((depth-1)*48+col)*stride+p*width;
            const auto destination=(q*48+col)*stride+p*width;
            std::copy_n(input.data()+source,width,expected.data()+destination);
        }
        call(cudaMemcpy(device.data,input.data(),bytes,cudaMemcpyHostToDevice));
        check(ops::FillTail(table,p,depth));
        call(cudaMemcpy(output.data(),device.data,bytes,cudaMemcpyDeviceToHost));
        check(output==expected);
    }
    check(!ops::FillTail(table,0,1)&&!ops::FillTail(table,0,4));
}
double test_confidence(){
    Buffer storage(ops::confidence_bytes),device(49152*sizeof(float));
    double worst=0;
    for(int n:{2,255,256,257,16385,49152})for(int mode=0;mode<4;++mode){
        std::vector<float> values(n);
        for(int i=0;i<n;++i)values[i]=float(std::sin(i*.117)*18.0+(i%333)*.03);
        if(mode==1)std::fill(values.begin(),values.end(),-3.5f);
        if(mode==2)values.front()=values.back()=120.0f;
        if(mode==3)values.back()=10000.0f;
        call(cudaMemcpy(device.data,values.data(),n*sizeof(float),cudaMemcpyHostToDevice));
        double entropy=0,margin=0;
        check(ops::Confidence(static_cast<const float *>(device.data),n,storage.data,entropy,margin));
        const double maximum=*std::max_element(values.begin(),values.end());
        double sum=0,weighted=0;
        for(double z:values){const auto e=std::exp(z-maximum);sum+=e;weighted+=e*(z-maximum);}
        const double reference=std::log(sum)-weighted/sum;
        std::partial_sort(values.begin(),values.begin()+2,values.end(),std::greater<float>());
        check(margin==double(values[0])-double(values[1]));
        worst=std::max(worst,std::abs(entropy-reference));
        check(std::abs(entropy-reference)<1e-9);
    }
    return worst;
}
}
int main(){
    size_t available=0,total=0;
    check(ops::SingleDiscreteDevice()&&ops::LiveMemory(available,total)&&available>=2ULL*1024*1024*1024);
    test_tail();
    const auto err=test_confidence();
    std::printf("{\"tail_cases\":6,\"physical_planes\":192,\"confidence_cases\":24,\"max_entropy_error\":%.17g,\"margin_exact\":true}\n",err);
}
