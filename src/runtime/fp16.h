#pragma once
#include <cstdint>
#include <cstring>

namespace heteroloop {
inline uint16_t ToHalf(float value) {
    uint32_t bits;std::memcpy(&bits,&value,sizeof(bits));
    const uint32_t sign=(bits>>16)&0x8000,exp=(bits>>23)&255,mant=bits&0x7fffff;
    if(exp==255)return uint16_t(sign|0x7c00|(mant?0x200:0));
    int e=int(exp)-127+15;
    if(e>=31)return uint16_t(sign|0x7c00);
    if(e<=0){
        if(e<-10)return uint16_t(sign);
        const uint32_t m=mant|0x800000;const unsigned shift=unsigned(14-e);
        return uint16_t(sign|((m+((1u<<(shift-1))-1)+((m>>shift)&1))>>shift));
    }
    const uint32_t rounded=mant+0xfff+((mant>>13)&1);
    if(rounded&0x800000){++e;return uint16_t(sign|(unsigned(e)<<10));}
    return uint16_t(sign|(unsigned(e)<<10)|(rounded>>13));
}
inline float FromHalf(uint16_t half) {
    const uint32_t sign=uint32_t(half&0x8000)<<16;uint32_t mant=half&1023;int exp=(half>>10)&31;uint32_t bits;
    if(exp==31)bits=sign|0x7f800000|(mant<<13);
    else if(exp==0){if(!mant)bits=sign;else {exp=-14;while(!(mant&1024)){mant<<=1;--exp;}bits=sign|(uint32_t(exp+127)<<23)|((mant&1023)<<13);}}
    else bits=sign|(uint32_t(exp-15+127)<<23)|(mant<<13);
    float result;std::memcpy(&result,&bits,sizeof(result));return result;
}
} // namespace heteroloop
