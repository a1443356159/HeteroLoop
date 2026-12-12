#pragma once
#include <cstddef>
#include <cstdint>

namespace heteroloop::cuda {
// Only a single visible, non-UMA, non-virtual device can use this path.
bool SingleDiscreteDevice();
bool LiveMemory(size_t & available,size_t & total);
struct Planes {uint16_t * row[4*24*2];};
bool FillTail(const Planes &,unsigned position,unsigned depth);
constexpr size_t confidence_bytes=64*4*sizeof(double);
bool Confidence(const float * logits,int count,void * scratch,double & entropy,double & margin);
}
