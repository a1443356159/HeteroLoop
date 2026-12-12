#include "runtime/kv_planes.h"
// V1 dense physical layout; all logical consistency lives in kv_manager.cpp.
#include <algorithm>

namespace heteroloop {
ContiguousKVPlaneManager::ContiguousKVPlaneManager(unsigned capacity, unsigned width,ModelLayout layout,bool lazy)
    :capacity_(capacity),width_(width),layout_(layout) {
    layout_.bytes(capacity,width);
    if(lazy&&!layout.segmented())fallback_.resize(capacity);
    else AllocateDense();
}
void ContiguousKVPlaneManager::AllocateDense(){
    if(!planes_.empty())return;
    if(allocated_bytes())throw std::logic_error("cannot replace live KV storage");
    fallback_.clear();planes_.resize(layout_.planes());
    for(auto & p:planes_)p.resize(size_t(capacity_)*width_);
}
uint64_t ContiguousKVPlaneManager::allocated_bytes() const {
    if(!planes_.empty())return bytes();
    uint64_t n=0;
    for(const auto & p:fallback_)n+=p.size()*sizeof(uint16_t);
    return n;
}
void ContiguousKVPlaneManager::ReserveHost(unsigned begin,unsigned end){
    if(!fallback_.empty())for(unsigned p=begin;p<end;++p)
        fallback_.at(p).resize(size_t(words_per_token())*kRounds);
}
void ContiguousKVPlaneManager::DropHost(unsigned begin,unsigned end){
    if(!fallback_.empty())for(unsigned p=begin;p<end;++p)
        std::vector<uint16_t>().swap(fallback_.at(p));
}
unsigned ContiguousKVPlaneManager::offset(unsigned round) const {
    if(!round||round>layout_.loops)throw std::out_of_range("inactive loop");
    return layout_.prelude+(layout_.last()?0:round-1)*layout_.core;
}
void ContiguousKVPlaneManager::Write(const KVSlice & s) {
    if (s.position >= capacity_ || !s.round || s.round > layout_.loops || s.data.size() != words_per_token())
        throw std::invalid_argument("KV slice layout");
    if(!fallback_.empty()){
        ReserveHost(s.position,s.position+1);
        std::copy(s.data.begin(),s.data.end(),fallback_[s.position].begin()+(s.round-1)*words_per_token());
        return;
    }
    for (unsigned l = 0; l < layout_.core; ++l)
        std::copy_n(s.data.begin() + l * width_, width_, planes_[offset(s.round)+l].begin() + s.position * width_);
}
void ContiguousKVPlaneManager::WritePacked(unsigned begin,unsigned end,const uint16_t * data,size_t words){
    if(!data||layout_.segmented()||begin>=end||end>capacity_||width_%2||
       words!=size_t(end-begin)*words_per_token()*kRounds)throw std::invalid_argument("packed KV layout");
    const size_t half=width_/2,span=size_t(end-begin)*half;
    ReserveHost(begin,end);
    for(size_t l=0;l<layout_.planes();++l){
        const auto * src=data+l*2*span;
        for(unsigned i=0;i<end-begin;++i){
            auto * dst=fallback_.empty()?planes_[l].data()+size_t(begin+i)*width_:fallback_[begin+i].data()+l*width_;
            std::copy_n(src+i*half,half,dst);
            std::copy_n(src+span+i*half,half,dst+half);
        }
    }
}
bool ContiguousKVPlaneManager::Matches(const KVSlice & s) const {
    if(s.position>=capacity_||!s.round||s.round>layout_.loops||s.data.size()!=words_per_token())return false;
    if(!fallback_.empty()){
        const auto & row=fallback_[s.position];
        return !row.empty()&&std::equal(s.data.begin(),s.data.end(),row.begin()+(s.round-1)*words_per_token());
    }
    for(unsigned l=0;l<layout_.core;++l){
        const auto first=s.data.begin()+l*width_;
        if(!std::equal(first,first+width_,planes_[offset(s.round)+l].begin()+s.position*width_))return false;
    }
    return true;
}
std::vector<uint16_t> ContiguousKVPlaneManager::Read(unsigned p, unsigned r) const {
    if (p >= capacity_ || !r || r > layout_.loops) throw std::out_of_range("KV coordinate");
    if(!fallback_.empty()){
        if(fallback_[p].empty())throw std::logic_error("KV position has no host backing");
        const auto first=fallback_[p].begin()+(r-1)*words_per_token();
        return {first,first+words_per_token()};
    }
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
