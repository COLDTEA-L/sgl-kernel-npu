#ifdef HEP_OLD_HELPER
#include "core.h"
namespace hep {
inline Choice PayloadChoice(Choice c,bool direct) {return direct?Choice{c.directBytes+c.relayBytes,0,0}:c;}
}
#endif
#define main hep_reference_main
#include "test_core.cc"
#undef main
#ifndef HEP_OLD_HELPER
#include "fast_plan_topology.h"
#endif

void HelperCatalog(Rank& r) {
    const auto world=r.c.world;
    r.c.maxPaths=8;r.paths.assign(world*world*8,hep::Path{});
    for(uint32_t s=0;s<world;++s) for(uint32_t d=0;d<world;++d) {
        auto* paths=&r.paths[(s*world+d)*8];
        paths[0]={1,0,UINT32_MAX,s*world+d,s*world+d};
        uint32_t p=1;
        for(uint32_t h=0;h<world;++h) if(s!=d && h!=s && h!=d)
            paths[p++]={1,1,h,s*world+h,h*world+d};
    }
}
void HelperMatrix(Rank& r,uint32_t tokens,uint32_t epoch,uint32_t pattern,bool reverse,bool oldPrimary=false) {
    std::fill(r.matrix.begin(),r.matrix.end(),0);
    for(uint32_t s=0;s<8;++s) for(uint32_t t=0;t<tokens;++t) {
        bool hit[8]{};
        for(uint32_t k=0;k<6;++k) {
            const auto d=pattern==1?0:pattern==2?s:pattern==3?(s==0?1:s):(s*3+t+k/2+epoch)%8;
            hit[d]=true;
        }
        const auto first=pattern==1?0:pattern==2?s:pattern==3?(s==0?1:s):(s*3+t+epoch)%8;
        const auto primary=oldPrimary?first:s;
        for(uint32_t d=0;d<8;++d) if(hit[d])
            ++r.matrix[(reverse?d:primary)*hep::CountPitch(r.c)+(reverse?primary:d)];
    }
}
int main() {
    try {
        for(uint32_t dtype:{hep::Bf16,hep::Fp8E4m3}) for(uint32_t tokens:{4U,8U})
            for(uint32_t pattern=0;pattern<4;++pattern) {
                uint64_t selected=0;uint64_t before=0,after=0;
                for(uint32_t phase:{hep::DispatchExpand,hep::CombinePrimary}) for(uint32_t epoch=0;epoch<8;++epoch) {
                    Rank r(0,8,8,256,5120,dtype,hep::Bf16);HelperCatalog(r);r.state.phase=phase;
                    HelperMatrix(r,tokens,epoch,pattern,phase==hep::CombinePrimary);
                    hep::PlanStats expected{};hep::Plan(r.c,r.mem(),true,&expected);
                    #ifndef HEP_OLD_HELPER
                    const auto choices=r.choices;
                    for(uint32_t rank=0;rank<8;++rank) {
                        r.c.rank=rank;r.state.relayBytes=r.state.relayFlows=0;
                        const auto topology=hep::BuildFastTopology(r.c,r.paths.data(),r.nodes.data(),r.capacities.data());
                        Check(!topology.enabled,"helper must use generic fallback");
                        hep::FastWork work{};hep::PlanStats actual{};hep::PlanTiming timing{};
                        hep::PlanConfigured(r.c,r.mem(),true,&topology,&work,&actual,&timing);
                        Check(timing.engine==1 && !r.state.error,"helper reference engine");
                        Check(actual.before==expected.before&&actual.after==expected.after&&actual.halfPeak==expected.halfPeak&&
                            actual.policy==expected.policy&&actual.moves==expected.moves,"helper fallback exact stats");
                        for(uint32_t f=0;f<64;++f) {
                            const auto a=r.choices[f],b=choices[f];
                            Check(a.directBytes==b.directBytes&&a.relayBytes==b.relayBytes&&a.path==b.path,"helper fallback exact choices");
                            if(a.relayBytes) Check(r.paths[f*8+a.path].kind==1,"helper selected kind");
                        }
                    }
                    #endif
                    if(pattern==1 || pattern==2 || (pattern==0&&tokens==8))
                        Check(!expected.accepted&&expected.moves==0,"saturated/local fixture correctly stays direct");
                    if(pattern==3) Check(expected.accepted&&expected.moves==1&&expected.after*2==expected.before,
                                         "isolated pair must split 50 percent on helper");
                    selected+=expected.moves;before=expected.before;after=expected.after;
                }
                std::printf("HELPER_CASE dtype=%u tokens=%u pattern=%s moves=%lu before=%lu after=%lu\n",
                    dtype,tokens,pattern==0?"spread":pattern==1?"hot":pattern==2?"local":"pair",selected,before,after);
            }
        uint64_t historical[2]{};
        for(uint32_t direction=0;direction<2;++direction) for(uint32_t epoch=0;epoch<100;++epoch) {
            Rank r(0,8,8,256,5120,hep::Fp8E4m3,hep::Bf16);HelperCatalog(r);
            r.state.phase=direction?hep::CombinePrimary:hep::DispatchExpand;
            HelperMatrix(r,8,epoch,epoch%3,direction,true);
            hep::PlanStats stats{};hep::Plan(r.c,r.mem(),true,&stats);historical[direction]+=stats.moves;
        }
        Check(historical[0]==544&&historical[1]==544,"historical first-expert layout yields 1088 helper flows");
        std::puts("HELPER_LAYOUT_HISTORY_PASS first_expert_dispatch=544 first_expert_combine=544");
        std::puts("HELPER_FALLBACK_PASS exact_reference=1 saturated_direct=1 pair_bidirectional=1 (CPU only)");
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"HELPER_FALLBACK_FAIL %s\n",e.what());return 1;}
}
