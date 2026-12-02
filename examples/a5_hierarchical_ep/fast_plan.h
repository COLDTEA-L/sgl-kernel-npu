#pragma once
#include "core.h"
#ifndef HEP_LOCAL
#define HEP_LOCAL
#endif
namespace hep {
constexpr uint32_t FastNodeSize=8;
// Immutable topology only. Counts/background/decisions are always per-call.
struct FastTopology {
    uint32_t enabled,count,node,ranks[FastNodeSize],paths[FastNodeSize*FastNodeSize];
};
// Explicit UB on AIV, ordinary memory in the CPU oracle. No GM scratch writes
// during trials, no world-sized choice/load resets, no capacity divisions.
struct FastWork {
    uint64_t bytes[64],fixedTx[8],fixedRx[8],tx[8],rx[8],sorted[8];
    uint32_t paths[64],ranks[8];
};
HEP_FN void OwnDirect(Config c,Memory m) {
    const auto stride=WireStride(c,m.state->phase);
    const auto error=m.state->error;
    for(uint32_t d=0;d<c.world;++d)
        Store(m.choices+uint64_t(c.rank)*c.world+d,
            Choice{error?0:m.matrix[uint64_t(c.rank)*CountPitch(c)+d]*stride,0,0});
}
HEP_FN void InsertDescending(HEP_LOCAL uint64_t* sorted,uint32_t count,uint64_t value) {
    uint32_t j=count;
    while(j && sorted[j-1]<value) {sorted[j]=sorted[j-1];--j;}
    sorted[j]=value;
}
// Minimum 64-byte water level for one port:
// ceil(fixed/64) + sum(max(flow/64 - level,0)) <= level.
// Sorting <=7 values makes a single prefix scan sufficient; no binary trials.
HEP_FN uint64_t PortLevel(HEP_LOCAL const uint64_t* sorted,uint32_t count,uint64_t fixed) {
    uint64_t sum=(fixed+63)/64,level=sum;
    for(uint32_t k=0;k<count;++k) {
        if(level>=sorted[k]) break;
        sum+=sorted[k];level=(sum+k+1)/(k+2);
    }
    return level;
}
HEP_FN uint64_t FastMove(uint64_t bytes,uint32_t path,uint32_t policy,uint64_t target) {
    if(!path || !policy) return 0;
    return policy==1?bytes/128*64:bytes>target?bytes-target:0;
}
HEP_FN uint64_t FastPeak(HEP_LOCAL FastWork* w,uint32_t n,uint32_t policy,uint64_t target) {
    for(uint32_t i=0;i<n;++i) {w->tx[i]=w->fixedTx[i];w->rx[i]=w->fixedRx[i];}
    uint64_t peak=0;
    for(uint32_t i=0;i<n;++i) for(uint32_t j=0;j<n;++j) if(i!=j) {
        const auto f=i*FastNodeSize+j;
        const auto bytes=w->bytes[f],move=FastMove(bytes,w->paths[f],policy,target);
        peak=Max(peak,bytes-move);w->tx[i]+=move;w->rx[j]+=move;
    }
    for(uint32_t i=0;i<n;++i) peak=Max(peak,Max(w->tx[i],w->rx[i]));
    return peak;
}
// Returns false BEFORE modifying choices/metrics if large budgets require the
// generic overflow-safe solver. Counts and errors were checked by PreparePlan.
HEP_FN bool CompactL1Plan(Config c,Memory m,HEP_GM const FastTopology* topology,
                         HEP_LOCAL FastWork* w,HEP_GM PlanStats* stats) {
    const uint32_t n=topology->count,pitch=CountPitch(c),node=topology->node;
    const uint64_t stride=WireStride(c,m.state->phase),limit=uint64_t{1}<<55;
    for(uint32_t i=0;i<n;++i) w->ranks[i]=topology->ranks[i];
    for(uint32_t i=0;i<n;++i) {
        const uint32_t s=w->ranks[i];
        uint64_t tx=m.matrix[uint64_t(s)*pitch+c.world+1];
        uint64_t rx=m.matrix[uint64_t(s)*pitch+c.world+2];
        if(tx>limit || rx>limit) return false;
        // Cross-node traffic stays fixed, but consumes the same local TX/RX.
        // All-local EP8 skips this scan entirely.
        if(n<c.world) for(uint32_t r=0;r<c.world;++r) if(m.nodes[r]!=node) {
            const auto out=m.matrix[uint64_t(s)*pitch+r]*stride;
            const auto in=m.matrix[uint64_t(r)*pitch+s]*stride;
            if(out>limit-tx || in>limit-rx) return false;
            tx+=out;rx+=in;
        }
        w->fixedTx[i]=tx;w->fixedRx[i]=rx;
        for(uint32_t j=0;j<n;++j) {
            const uint32_t f=i*FastNodeSize+j;
            const auto bytes=i==j?0:m.matrix[uint64_t(s)*pitch+w->ranks[j]]*stride;
            if(bytes>limit || bytes%64) return false;
            w->bytes[f]=bytes;w->paths[f]=topology->paths[f];
        }
    }
    PlanStats report{};
    report.before=FastPeak(w,n,0,0);report.after=report.before;
    report.halfPeak=FastPeak(w,n,1,0);
    if(report.halfPeak<report.after) {report.after=report.halfPeak;report.policy=1;}
    uint64_t level=0;
    for(uint32_t i=0;i<n;++i) {
        uint32_t count=0;
        for(uint32_t j=0;j<n;++j) if(i!=j) {
            const uint32_t f=i*FastNodeSize+j;
            if(w->paths[f]) InsertDescending(w->sorted,count++,w->bytes[f]/64);
            else level=Max(level,w->bytes[f]/64);
        }
        level=Max(level,PortLevel(w->sorted,count,w->fixedTx[i]));
        count=0;
        for(uint32_t j=0;j<n;++j) if(i!=j) {
            const uint32_t f=j*FastNodeSize+i;
            if(w->paths[f]) InsertDescending(w->sorted,count++,w->bytes[f]/64);
        }
        level=Max(level,PortLevel(w->sorted,count,w->fixedRx[i]));
    }
    const uint64_t target=level*64,waterPeak=FastPeak(w,n,2,target);
    if(waterPeak<report.after) {report.after=waterPeak;report.policy=2;}
    report.accepted=report.policy!=0;
    uint64_t ownBytes=0,ownFlows=0;
    for(uint32_t i=0;i<n;++i) for(uint32_t j=0;j<n;++j) if(i!=j) {
        const uint32_t f=i*FastNodeSize+j;
        const auto bytes=w->bytes[f],move=FastMove(bytes,w->paths[f],report.policy,target);
        if(move) ++report.moves;
        if(w->ranks[i]==c.rank) {
            Store(m.choices+uint64_t(c.rank)*c.world+w->ranks[j],Choice{bytes-move,move,move?w->paths[f]:0});
            ownBytes+=move;ownFlows+=move!=0;
        }
    }
    m.state->relayBytes+=ownBytes;m.state->relayFlows+=ownFlows;
    if(stats) Store(stats,report);
    return true;
}
HEP_FN void PlanConfigured(Config c,Memory m,bool multipath,
                          HEP_GM const FastTopology* topology,HEP_LOCAL FastWork* w,
                          HEP_GM PlanStats* stats=nullptr) {
    if(!multipath || topology->enabled) {
        PreparePlan(c,m);OwnDirect(c,m);
        if(!multipath || m.state->error) {if(stats) Store(stats,PlanStats{});return;}
        if(CompactL1Plan(c,m,topology,w,stats)) return;
    }
    Plan(c,m,multipath,stats);
}
} // namespace hep
