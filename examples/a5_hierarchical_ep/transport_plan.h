#pragma once
#include "core.h"
namespace hep {
// Validates all rows/columns before publishing ANY raw payload address.
// Signed negative counts and shape disagreement take the same error rendezvous.
HEP_FN void LoadTransportMatrix(Config c,Memory m,HEP_GM const int64_t* input,
    bool transpose,uint64_t sendRows,uint64_t recvRows) {
    const auto pitch=CountPitch(c);
    for(uint32_t s=0;s<c.world;++s) {
        uint64_t sum=0;
        for(uint32_t d=0;d<c.world;++d) {
            const auto value=input[transpose?uint64_t(d)*c.world+s:uint64_t(s)*c.world+d];
            if(value<0||uint64_t(value)>c.capacity) m.state->error=BadRecord;
            const auto count=value<0||uint64_t(value)>c.capacity?0:uint64_t(value);
            m.matrix[uint64_t(s)*pitch+d]=count;sum+=count;
        }
        if(sum>c.capacity) m.state->error=Capacity;
        for(uint32_t d=c.world;d<pitch;++d) m.matrix[uint64_t(s)*pitch+d]=0;
    }
    uint64_t sent=0,received=0;
    for(uint32_t p=0;p<c.world;++p) {
        sent+=m.matrix[uint64_t(c.rank)*pitch+p];
        received+=m.matrix[uint64_t(p)*pitch+c.rank];
    }
    if(sent!=sendRows||received!=recvRows) m.state->error=BadRecord;
    m.state->packed=sent;
}
}
