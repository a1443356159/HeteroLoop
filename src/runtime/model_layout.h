#pragma once
#include <cstdint>
#include <stdexcept>

namespace heteroloop {
// Four is the bounded scheduling/metadata capacity, not the active loop count.
constexpr unsigned kRounds=4,kPhysicalLayers=24,kContextLimit=2048;
enum class CacheMode { PerLoop, LastLoop };
enum class ModuleTask { Decode, CoreRepair, FullRepair };
struct ModelLayout {
    unsigned prelude=0,core=kPhysicalLayers,coda=0,loops=kRounds,hidden=2048;
    CacheMode cache=CacheMode::PerLoop;
    unsigned window=0,full_every=0;
    static ModelLayout Dory(unsigned loops=4,CacheMode cache=CacheMode::PerLoop){
        return {8,20,8,loops,2560,cache,1024,4};
    }
    bool segmented() const {return prelude||coda;}
    bool last() const {return cache==CacheMode::LastLoop;}
    unsigned planes() const {return prelude+core*(last()?1:loops)+coda;}
    unsigned checkpoint_words() const {return hidden*(segmented()?2:1);}
    uint64_t bytes(unsigned capacity,unsigned width) const {
        Validate();
        if(!capacity||capacity>kContextLimit||!width||width>4096)throw std::invalid_argument("KV geometry");
        return uint64_t(capacity)*width*planes()*sizeof(uint16_t);
    }
    unsigned first_key(unsigned physical_layer,unsigned position) const {
        if(physical_layer>=prelude+core+coda)throw std::out_of_range("attention layer");
        if(!window||!full_every||(physical_layer+1)%full_every==0||position<window)return 0;
        return position-window+1;
    }
    bool operator==(const ModelLayout & b) const {
        return prelude==b.prelude&&core==b.core&&coda==b.coda&&loops==b.loops&&hidden==b.hidden&&
            cache==b.cache&&window==b.window&&full_every==b.full_every;
    }
    void Validate() const {
        if(!loops||loops>kRounds||!core||core>256||prelude>256||coda>256||!hidden||hidden>16384||
           (cache!=CacheMode::PerLoop&&cache!=CacheMode::LastLoop)||bool(window)!=bool(full_every)||
           (segmented()?(!prelude||!coda):!(*this==ModelLayout{})))
            throw std::invalid_argument("unsupported recurrent model layout");
    }
};
// Output KV retains the depth and exact core version used at readout.
struct ModuleVersion {
    uint64_t input=0,output=0,output_source=0;
    unsigned ready=0,output_depth=0;
};
}
