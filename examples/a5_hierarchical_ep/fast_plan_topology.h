#pragma once
#include "fast_plan.h"
// Host-only eligibility check. It never sees a batch's token counts.
namespace hep {
inline FastTopology BuildFastTopology(Config c,const Path* paths,const uint32_t* nodes,
                                     const uint32_t* capacities) {
    FastTopology t{};t.node=nodes[c.rank];
    for(uint32_t r=0;r<c.world;++r) if(nodes[r]==t.node) {
        if(t.count==FastNodeSize) return FastTopology{};
        t.ranks[t.count++]=r;
    }
    // Current runtime uses capacity=1000. Any future heterogeneous bandwidth
    // mapping automatically retains the generic capacity-aware solver.
    for(uint32_t r=0;r<c.resources;++r) if(capacities[r]!=1000) return FastTopology{};
    for(uint32_t s=0;s<c.world;++s) for(uint32_t d=0;d<c.world;++d) if(s!=d) {
        if(nodes[s]!=t.node && nodes[d]!=t.node) continue;
        const auto& base=paths[(uint64_t(s)*c.world+d)*c.maxPaths];
        if(!base.valid) return FastTopology{};
        if(nodes[s]!=nodes[d]) {
            if(base.resource0!=c.world*c.world+2*s || base.resource1!=c.world*c.world+2*d+1)
                return FastTopology{};
        } else if(base.resource0!=uint64_t(s)*c.world+d || base.resource1!=base.resource0)
            return FastTopology{};
    }
    for(uint32_t i=0;i<t.count;++i) for(uint32_t j=0;j<t.count;++j) if(i!=j) {
        const auto s=t.ranks[i],d=t.ranks[j];
        for(uint32_t p=1;p<c.maxPaths;++p) {
            const auto& alt=paths[(uint64_t(s)*c.world+d)*c.maxPaths+p];
            if(!alt.valid) continue;
            if(alt.resource0!=c.world*c.world+2*s || alt.resource1!=c.world*c.world+2*d+1)
                return FastTopology{};
            if(!t.paths[i*FastNodeSize+j]) t.paths[i*FastNodeSize+j]=p;
        }
    }
    t.enabled=1;return t;
}
}
