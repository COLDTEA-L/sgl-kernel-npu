#define main hep_reference_main
#include "test_core.cc"
#undef main
#include "fast_plan_topology.h"
#include <chrono>

uint64_t EvaluateNode(Rank& r,const std::vector<hep::Choice>& choices) {
    const auto c=r.c;const auto pitch=hep::CountPitch(c);
    std::vector<uint64_t> loads(c.resources,0);
    for(uint32_t s=0;s<c.world;++s) {
        loads[c.world*c.world+2*s]=r.matrix[uint64_t(s)*pitch+c.world+1];
        loads[c.world*c.world+2*s+1]=r.matrix[uint64_t(s)*pitch+c.world+2];
    }
    for(uint32_t s=0;s<c.world;++s) for(uint32_t d=0;d<c.world;++d) if(s!=d) {
        const auto f=s*c.world+d;const auto x=choices[f];
        Check(x.directBytes+x.relayBytes==r.matrix[uint64_t(s)*pitch+d]*hep::WireStride(c,r.state.phase),"fast coverage");
        Check(x.directBytes%64==0 && x.relayBytes%64==0,"fast alignment");
        const auto base=r.paths[f*c.maxPaths];
        loads[base.resource0]+=x.directBytes;
        if(base.resource1!=base.resource0) loads[base.resource1]+=x.directBytes;
        if(x.relayBytes) {
            Check(x.path && x.path<c.maxPaths && r.paths[f*c.maxPaths+x.path].valid,"fast path exists");
            const auto alt=r.paths[f*c.maxPaths+x.path];
            Check(r.nodes[s]==r.nodes[c.rank] && r.nodes[d]==r.nodes[c.rank],"fast node scope");
            loads[alt.resource0]+=x.relayBytes;
            if(alt.resource1!=alt.resource0) loads[alt.resource1]+=x.relayBytes;
        }
    }
    uint64_t peak=0;
    for(uint32_t s=0;s<c.world;++s) if(r.nodes[s]==r.nodes[c.rank]) {
        for(uint32_t d=0;d<c.world;++d) if(r.nodes[d]==r.nodes[c.rank]) peak=std::max(peak,loads[s*c.world+d]);
        peak=std::max(peak,std::max(loads[c.world*c.world+2*s],loads[c.world*c.world+2*s+1]));
    }
    return peak;
}
void VerifyFast(Rank& r) {
    const uint32_t rank=r.c.rank;
    const auto topology=hep::BuildFastTopology(r.c,r.paths.data(),r.nodes.data(),r.capacities.data());
    Check(topology.enabled,"fast eligible");
    r.state.relayBytes=r.state.relayFlows=0;
    hep::PlanStats reference{};hep::Plan(r.c,r.mem(),true,&reference);
    hep::DirectPlan(r.c,r.mem(),false);
    auto assembled=r.choices;
    hep::PlanStats first{};
    for(uint32_t i=0;i<topology.count;++i) {
        r.c.rank=topology.ranks[i];r.state.relayBytes=r.state.relayFlows=0;
        const auto t=hep::BuildFastTopology(r.c,r.paths.data(),r.nodes.data(),r.capacities.data());
        hep::FastWork work{};hep::PlanStats stats{};
        hep::PlanConfigured(r.c,r.mem(),true,&t,&work,&stats);
        Check(!r.state.error,"fast unexpected error");
        const auto narrowChoices=r.choices;
        const auto narrowBytes=r.state.relayBytes,narrowFlows=r.state.relayFlows;
        auto wide=t;wide.narrow=0;
        hep::PlanStats wideStats{};
        r.state.relayBytes=r.state.relayFlows=0;
        hep::PlanConfigured(r.c,r.mem(),true,&wide,&work,&wideStats);
        Check(stats.before==wideStats.before && stats.after==wideStats.after &&
            stats.halfPeak==wideStats.halfPeak && stats.policy==wideStats.policy &&
            stats.moves==wideStats.moves && stats.accepted==wideStats.accepted,"register32/compact64 exact stats");
        Check(narrowBytes==r.state.relayBytes && narrowFlows==r.state.relayFlows,"register32/compact64 metrics");
        for(uint32_t d=0;d<r.c.world;++d) {
            const auto f=r.c.rank*r.c.world+d;
            Check(narrowChoices[f].directBytes==r.choices[f].directBytes &&
                narrowChoices[f].relayBytes==r.choices[f].relayBytes &&
                narrowChoices[f].path==r.choices[f].path,"register32/compact64 exact choices");
        }
        Check(stats.before==reference.before && stats.halfPeak==reference.halfPeak,"fast baseline exact");
        Check(stats.after<=std::min(stats.before,stats.halfPeak),"fast cannot worsen baselines");
        Check(stats.after<=reference.after+63,"fast within one aligned quantum of reference or better");
        Check(stats.accepted?stats.after<stats.before:stats.after==stats.before,"fast strict decrease");
        if(!i) first=stats;
        else Check(stats.before==first.before&&stats.after==first.after&&stats.moves==first.moves&&stats.policy==first.policy,"node agreement");
        uint64_t ownBytes=0,ownMoves=0;
        for(uint32_t d=0;d<r.c.world;++d) {
            const uint32_t f=r.c.rank*r.c.world+d;
            assembled[f]=r.choices[f];ownBytes+=r.choices[f].relayBytes;ownMoves+=r.choices[f].relayBytes!=0;
        }
        Check(ownBytes==r.state.relayBytes && ownMoves==r.state.relayFlows,"per-rank metrics");
    }
    r.c.rank=rank;
    Check(EvaluateNode(r,assembled)==first.after,"fast reconstruct peak");
    uint64_t moves=0;for(auto x:assembled) moves+=x.relayBytes!=0;
    Check(moves==first.moves,"fast node moves");
}
int main() {
 try {
    uint64_t seed=71;auto next=[&] {seed=seed*6364136223846793005ULL+1;return seed;};
    // Exhaustive zero/one network inputs plus random/boundary full-width ports.
    for(uint32_t trial=0;trial<20256;++trial) {
        uint32_t v[8]{};
        for(uint32_t i=0;i<7;++i) v[i]=trial<256?((trial>>i)&1):
            trial==256?hep::FastUnitLimit:next()%(uint64_t(hep::FastUnitLimit)+1);
        std::swap(v[7],v[trial%8]); // self can appear at any port position
        const uint32_t fixed=trial<256?trial%3:trial==256?hep::FastUnitLimit:next()%(uint64_t(hep::FastUnitLimit)+1);
        uint64_t sorted[8];for(uint32_t i=0;i<8;++i)sorted[i]=v[i];
        std::sort(sorted,sorted+8,std::greater<uint64_t>());
        Check(hep::RegisterPortLevel(v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],fixed)==
            hep::PortLevel(sorted,8,uint64_t(fixed)*64),"register network exact port level");
    }
    size_t cases=0;
    for(uint32_t world:{1U,2U,8U,16U,17U,32U,64U,128U}) {
        Rank r(0,world,8,2048,7,hep::Fp8E4m3,hep::Bf16);
        for(uint32_t iteration=0;iteration<12;++iteration) {
            r.c.rank=iteration%world;r.state.phase=iteration%2?hep::DispatchExpand:hep::CombinePrimary;
            r.c.matrixRecordBytes=iteration%2?5312:10240;
            for(uint32_t s=0;s<world;++s) {
                for(uint32_t d=0;d<world;++d)
                    r.matrix[s*hep::CountPitch(r.c)+d]=iteration==0?0:next()%8;
                r.matrix[s*hep::CountPitch(r.c)+world+1]=iteration%3?next()%77777:0;
                r.matrix[s*hep::CountPitch(r.c)+world+2]=iteration%3?next()%77777:0;
            }
            // Missing alternates must keep those edges direct.
            for(uint32_t s=0;s<world;++s) for(uint32_t d=0;d<world;++d)
                r.paths[(s*world+d)*r.c.maxPaths+1].valid=r.nodes[s]==r.nodes[d] && (iteration%3==0 || next()%3!=0);
            VerifyFast(r);++cases;
        }
    }
    // Non-contiguous physical-node ranks; EP size is not encoded as rank/8.
    Rank odd(0,16,8,2048);for(uint32_t r=0;r<16;++r) odd.nodes[r]=r%2;
    for(uint32_t s=0;s<16;++s) for(uint32_t d=0;d<16;++d) {
        auto* p=&odd.paths[(s*16+d)*odd.c.maxPaths];
        p[0]=odd.nodes[s]==odd.nodes[d]?hep::Path{1,0,UINT32_MAX,s*16+d,s*16+d}:hep::Path{1,2,UINT32_MAX,256+2*s,256+2*d+1};
        p[1]={uint32_t(odd.nodes[s]==odd.nodes[d]),2,UINT32_MAX,256+2*s,256+2*d+1};
        odd.matrix[s*hep::CountPitch(odd.c)+d]=next()%8;
    }
    VerifyFast(odd);++cases;
    // Host rejects helper/heterogeneous/oversized-node topologies, not EP32+.
    odd.paths[(0*16+2)*odd.c.maxPaths+1]={1,1,4,4,4*16+2};
    Check(!hep::BuildFastTopology(odd.c,odd.paths.data(),odd.nodes.data(),odd.capacities.data()).enabled,"helper fallback");
    Rank r(0,8,8,2048);r.capacities[1]=800;
    Check(!hep::BuildFastTopology(r.c,r.paths.data(),r.nodes.data(),r.capacities.data()).enabled,"capacity fallback");
    for(auto& n:odd.nodes)n=0;
    Check(!hep::BuildFastTopology(odd.c,odd.paths.data(),odd.nodes.data(),odd.capacities.data()).enabled,"large node fallback");
    r.capacities[1]=1000;
    auto t=hep::BuildFastTopology(r.c,r.paths.data(),r.nodes.data(),r.capacities.data());
    hep::FastWork w{};hep::PlanStats stats{};
    r.matrix[8]=(hep::BadRoute);hep::PlanConfigured(r.c,r.mem(),true,&t,&w,&stats);
    Check(r.state.error==hep::BadRoute,"distributed error retained");
    for(uint32_t d=0;d<8;++d) Check(r.choices[d].directBytes==0&&r.choices[d].relayBytes==0,"error zero payload");
    r.state={};r.matrix[8]=0;r.matrix[0]=r.c.capacity+1;
    hep::PlanConfigured(r.c,r.mem(),true,&t,&w,&stats);
    Check(r.state.error==hep::Capacity,"capacity retained");
    r.state={};r.matrix[0]=0;r.matrix[9]=uint64_t{1}<<60;
    Check(!hep::CompactL1Plan(r.c,r.mem(),&t,&w,&stats),"extreme budget fallback");
    // Runtime range fallback, without allocating a huge payload arena.
    r.state={};r.matrix[9]=0;r.c.capacity=UINT32_MAX;r.c.matrixRecordBytes=64;
    r.matrix[1]=uint64_t(hep::FastUnitLimit)+1;
    hep::PlanTiming timing{};
    hep::PlanConfigured(r.c,r.mem(),true,&t,&w,&stats,&timing);
    Check(timing.engine==2 && !r.state.error,"oversized flow compact64 fallback");
    r.matrix[1]=1;r.matrix[9]=uint64_t(hep::FastUnitLimit)*64+1;
    hep::PlanConfigured(r.c,r.mem(),true,&t,&w,&stats,&timing);
    Check(timing.engine==2 && !r.state.error,"oversized background compact64 fallback");
    // Exhaustive aligned oracle for a small port, including unavailable edges
    // and non-aligned fixed traffic. PortLevel must choose the FIRST feasible q.
    for(uint64_t a=0;a<12;++a) for(uint64_t b=0;b<12;++b) for(uint64_t fixed=0;fixed<200;fixed+=17) {
        uint64_t sorted[2]={std::max(a,b),std::min(a,b)};
        const auto got=hep::PortLevel(sorted,2,fixed);
        uint64_t q=0;while((fixed+63)/64+(a>q?a-q:0)+(b>q?b-q:0)>q)++q;
        Check(got==q,"closed form vs exhaustive feasibility");
    }
    std::printf("FAST_PLAN_PASS register32_exact=1 network_cases=20256 cases=%zu worlds=1,2,8,16,17,32,64,128 node_scope/offsets/metrics/fallbacks (CPU only)\n",cases);
    return 0;
 } catch(const std::exception& e) {std::fprintf(stderr,"FAST_PLAN_FAIL %s\n",e.what());return 1;}
}
