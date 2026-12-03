#pragma once
// Included by fast_plan.h after the shared topology/work declarations.
namespace hep {
constexpr uint32_t FastUnitLimit=0x0fffffffU;
HEP_FN uint32_t Max32(uint32_t a,uint32_t b) {return a>b?a:b;}
HEP_FN void SortPair(uint32_t& a,uint32_t& b) {
    const auto hi=a>b?a:b,lo=a>b?b:a;a=hi;b=lo;
}
// Fixed 8-input bitonic network, all compare/exchanges on scalar registers.
// One input is always zero (self), so only 7 nonzero prefixes are needed.
HEP_FN uint32_t RegisterPortLevel(uint32_t a,uint32_t b,uint32_t c,uint32_t d,
    uint32_t e,uint32_t f,uint32_t g,uint32_t h,uint32_t fixed) {
    SortPair(a,b);SortPair(d,c);SortPair(e,f);SortPair(h,g);
    SortPair(a,c);SortPair(b,d);SortPair(g,e);SortPair(h,f);
    SortPair(a,b);SortPair(c,d);SortPair(f,e);SortPair(h,g);
    SortPair(a,e);SortPair(b,f);SortPair(c,g);SortPair(d,h);
    SortPair(a,c);SortPair(b,d);SortPair(e,g);SortPair(f,h);
    SortPair(a,b);SortPair(c,d);SortPair(e,f);SortPair(g,h);
    // max_k ceil((fixed + sum(top k))/(k+1)) is the water level.
    // Literal divisors enable strength reduction; no 64-bit variable divide.
    uint32_t sum=fixed,level=fixed;
    sum+=a;level=Max32(level,(sum+1)/2);
    sum+=b;level=Max32(level,(sum+2)/3);
    sum+=c;level=Max32(level,(sum+3)/4);
    sum+=d;level=Max32(level,(sum+4)/5);
    sum+=e;level=Max32(level,(sum+5)/6);
    sum+=f;level=Max32(level,(sum+6)/7);
    sum+=g;level=Max32(level,(sum+7)/8);
    return level;
}
HEP_FN uint64_t Peak32(HEP_LOCAL FastWork32* w,uint32_t n,uint32_t direct) {
    uint64_t peak=uint64_t(direct)*64;
    for(uint32_t i=0;i<n;++i) {
        peak=Max(peak,uint64_t(w->tx[i])*64-w->biasTx[i]);
        peak=Max(peak,uint64_t(w->rx[i])*64-w->biasRx[i]);
    }
    return peak;
}
HEP_FN bool CompactL1Plan32(Config c,Memory m,HEP_GM const FastTopology* topology,
                          HEP_LOCAL FastWork32* w,HEP_GM PlanStats* stats,PlanTiming* timing=nullptr) {
    if(timing) timing->engine=3;
    const uint32_t n=topology->count,pitch=CountPitch(c),node=topology->node;
    const uint64_t stride=WireStride(c,m.state->phase),limit=uint64_t(FastUnitLimit)*64;
    for(uint32_t i=0;i<n;++i) w->ranks[i]=topology->ranks[i];
    uint64_t fixedPeak=0;
    for(uint32_t i=0;i<n;++i) {
        const uint32_t s=w->ranks[i];
        uint64_t tx=m.matrix[uint64_t(s)*pitch+c.world+1],rx=m.matrix[uint64_t(s)*pitch+c.world+2];
        if(tx>limit || rx>limit) return false;
        if(n<c.world) for(uint32_t r=0;r<c.world;++r) if(m.nodes[r]!=node) {
            const auto out=m.matrix[uint64_t(s)*pitch+r]*stride,in=m.matrix[uint64_t(r)*pitch+s]*stride;
            if(out>limit-tx || in>limit-rx) return false;
            tx+=out;rx+=in;
        }
        const uint32_t tq=(tx+63)/64,rq=(rx+63)/64;
        w->fixedTx[i]=w->tx[i]=tq;w->fixedRx[i]=w->rx[i]=rq;
        w->biasTx[i]=uint64_t(tq)*64-tx;w->biasRx[i]=uint64_t(rq)*64-rx;
        fixedPeak=Max(fixedPeak,Max(tx,rx));
    }
    uint32_t before=0,halfDirect=0,halfMoves=0,level=0;
    // Fill padding with zero for the fixed-size register network.
    for(uint32_t i=0;i<8;++i) for(uint32_t j=0;j<8;++j) {
        const uint32_t f=i*8+j;
        uint32_t units=0,path=0;
        if(i<n && j<n && i!=j) {
            const auto bytes=m.matrix[uint64_t(w->ranks[i])*pitch+w->ranks[j]]*stride;
            if(bytes>limit || bytes%64) return false;
            units=bytes/64;path=topology->paths[f];
        }
        w->units[f]=units;w->paths[f]=path;w->movable[f]=path?units:0;
        const uint32_t half=path?units/2:0;
        before=Max32(before,units);halfDirect=Max32(halfDirect,units-half);
        if(half) {w->tx[i]+=half;w->rx[j]+=half;++halfMoves;}
        if(!path) level=Max32(level,units);
    }
    PlanStats report{};report.before=Max(fixedPeak,uint64_t(before)*64);report.after=report.before;
    report.halfPeak=Peak32(w,n,halfDirect);
    if(report.halfPeak<report.after) {report.after=report.halfPeak;report.policy=1;}
    if(timing) timing->loaded=PlanClock();
    for(uint32_t i=0;i<n;++i) {
        const auto* row=w->movable+8*i;
        level=Max32(level,RegisterPortLevel(row[0],row[1],row[2],row[3],row[4],row[5],row[6],row[7],w->fixedTx[i]));
        const auto* col=w->movable+i;
        level=Max32(level,RegisterPortLevel(col[0],col[8],col[16],col[24],col[32],col[40],col[48],col[56],w->fixedRx[i]));
        w->tx[i]=w->fixedTx[i];w->rx[i]=w->fixedRx[i];
    }
    uint32_t waterDirect=0,waterMoves=0;
    for(uint32_t i=0;i<n;++i) for(uint32_t j=0;j<n;++j) if(i!=j) {
        const auto f=i*8+j,spill=w->movable[f],units=w->units[f];
        const uint32_t move=spill>level?spill-level:0;
        waterDirect=Max32(waterDirect,units-move);w->tx[i]+=move;w->rx[j]+=move;waterMoves+=move!=0;
    }
    const uint64_t waterPeak=Peak32(w,n,waterDirect);
    if(waterPeak<report.after) {report.after=waterPeak;report.policy=2;}
    report.accepted=report.policy!=0;
    report.moves=report.policy==2?waterMoves:report.policy==1?halfMoves:0;
    if(timing) timing->solved=PlanClock();
    uint32_t own=0;for(uint32_t i=0;i<n;++i) if(w->ranks[i]==c.rank) own=i;
    uint64_t ownBytes=0,ownFlows=0;
    for(uint32_t j=0;j<n;++j) if(own!=j) {
        const auto f=own*8+j,units=w->units[f],path=w->paths[f];
        const uint32_t move=(!path || !report.policy)?0:report.policy==1?units/2:units>level?units-level:0;
        Store(m.choices+uint64_t(c.rank)*c.world+w->ranks[j],
            Choice{uint64_t(units-move)*64,uint64_t(move)*64,move?path:0});
        ownBytes+=uint64_t(move)*64;ownFlows+=move!=0;
    }
    m.state->relayBytes+=ownBytes;m.state->relayFlows+=ownFlows;
    if(stats) Store(stats,report);
    return true;
}
}
