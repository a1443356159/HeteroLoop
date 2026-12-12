#include "runtime/kv_planes.h"
// V1 dense physical layout; all logical consistency lives in kv_manager.cpp.
#include <algorithm>

namespace heteroloop {
ContiguousKVPlaneManager::ContiguousKVPlaneManager(unsigned capacity, unsigned width,ModelLayout layout)
    :capacity_(capacity),width_(width),layout_(layout) {
    layout_.bytes(capacity,width);
    planes_.resize(layout_.planes());
    for (auto & p : planes_) p.resize(size_t(capacity) * width);
}
unsigned ContiguousKVPlaneManager::offset(unsigned round) const {
    if(!round||round>layout_.loops)throw std::out_of_range("inactive loop");
    return layout_.prelude+(layout_.last()?0:round-1)*layout_.core;
}
void ContiguousKVPlaneManager::Write(const KVSlice & s) {
    if (s.position >= capacity_ || !s.round || s.round > layout_.loops || s.data.size() != words_per_token())
        throw std::invalid_argument("KV slice layout");
    for (unsigned l = 0; l < layout_.core; ++l)
        std::copy_n(s.data.begin() + l * width_, width_, planes_[offset(s.round)+l].begin() + s.position * width_);
}
void ContiguousKVPlaneManager::WritePacked(unsigned begin,unsigned end,const uint16_t * data,size_t words){
    if(!data||layout_.segmented()||begin>=end||end>capacity_||width_%2||
       words!=size_t(end-begin)*words_per_token()*kRounds)throw std::invalid_argument("packed KV layout");
    const size_t half=width_/2,span=size_t(end-begin)*half;
    for(size_t l=0;l<planes_.size();++l){
        auto * dst=planes_[l].data()+size_t(begin)*width_;
        const auto * src=data+l*2*span;
        for(unsigned i=0;i<end-begin;++i){
            std::copy_n(src+i*half,half,dst+i*width_);
            std::copy_n(src+span+i*half,half,dst+i*width_+half);
        }
    }
}
bool ContiguousKVPlaneManager::Matches(const KVSlice & s) const {
    if(s.position>=capacity_||!s.round||s.round>layout_.loops||s.data.size()!=words_per_token())return false;
    for(unsigned l=0;l<layout_.core;++l){
        const auto first=s.data.begin()+l*width_;
        if(!std::equal(first,first+width_,planes_[offset(s.round)+l].begin()+s.position*width_))return false;
    }
    return true;
}
std::vector<uint16_t> ContiguousKVPlaneManager::Read(unsigned p, unsigned r) const {
    if (p >= capacity_ || !r || r > layout_.loops) throw std::out_of_range("KV coordinate");
    std::vector<uint16_t> result(words_per_token());
    for (unsigned l = 0; l < layout_.core; ++l)
        std::copy_n(planes_[offset(r)+l].begin() + p * width_, width_, result.begin() + l * width_);
    return result;
}
void ContiguousKVPlaneManager::Materialize(unsigned p, unsigned s, unsigned t) { Write({p, t, Read(p, s)}); }
uint64_t ContiguousKVPlaneManager::bytes() const {return layout_.bytes(capacity_,width_);}
void ContiguousKVPlaneManager::WriteFixed(unsigned p,bool output,const std::vector<uint16_t> & v){
    const unsigned n=output?layout_.coda:layout_.prelude,first=output?layout_.planes()-n:0;
    if(p>=capacity_||!n||v.size()!=width_*n)throw std::invalid_argument("fixed block KV geometry");
    for(unsigned i=0;i<n;++i)std::copy_n(v.begin()+i*width_,width_,planes_[first+i].begin()+p*width_);
}
std::vector<uint16_t> ContiguousKVPlaneManager::ReadFixed(unsigned p,bool output) const {
    const unsigned n=output?layout_.coda:layout_.prelude,first=output?layout_.planes()-n:0;
    if(p>=capacity_||!n)throw std::out_of_range("fixed block position");
    std::vector<uint16_t> v(n*width_);
    for(unsigned i=0;i<n;++i)std::copy_n(planes_[first+i].begin()+p*width_,width_,v.begin()+i*width_);
    return v;
}
} // namespace heteroloop
