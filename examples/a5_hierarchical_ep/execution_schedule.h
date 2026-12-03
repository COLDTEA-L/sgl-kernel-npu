#pragma once
#include "core.h"
namespace hep {
// The fast path removes only source-owned, intra-node primary/return stages.
// Logical partitions or physical nodes must not be inferred from EP size.
HEP_FN bool SingleGroupEligible(uint32_t world,const uint32_t* groups,
    const uint32_t* nodes,bool indexed) {
    if(!indexed||!world||!groups||!nodes) return false;
    for(uint32_t rank=1;rank<world;++rank)
        if(groups[rank]!=groups[0]||nodes[rank]!=nodes[0]) return false;
    return true;
}
HEP_FN uint32_t PayloadStages(bool singleGroup) {return singleGroup?1:2;}
HEP_FN uint32_t DispatchEpochs(bool singleGroup) {return 2*PayloadStages(singleGroup);}
HEP_FN uint32_t CombineEpochs(bool singleGroup,bool reuse) {return singleGroup?2:reuse?3:4;}
}
