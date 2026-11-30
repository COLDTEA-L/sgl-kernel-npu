#include "core.h"
#include "schedule.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
void Check(bool ok,const char* why) {if(!ok) throw std::runtime_error(why);}
struct Rank {
    hep::Config c;
    std::vector<uint8_t> send,recv,accum;
    std::vector<uint64_t> counts,matrix,offsets,loads;
    std::vector<uint32_t> index,groups,capacities;
    std::vector<hep::Mapping> mapping;
    std::vector<hep::Choice> choices;
    std::vector<hep::Path> paths;
    hep::State state{};
    std::vector<float> input,weights,expertInput,expertOutput,output;
    std::vector<int32_t> routes,experts,ids;
    uint64_t valid=0;
    Rank(uint32_t rank,uint32_t world,uint32_t groupSize,uint32_t capacity=0)
        : c{rank,world,3,7,6,capacity?capacity:world*3*6,3,world*world+2*world} {
        send.resize(c.capacity*hep::Stride(c));recv.resize(send.size());accum.resize(send.size());
        counts.resize(world+3);matrix.resize(world*(world+3));offsets.resize(2*world);
        loads.resize(c.resources);index.resize(world*c.tokens);groups.resize(world);
        capacities.resize(c.resources,1000);mapping.resize(c.capacity);choices.resize(world*world);
        paths.resize(world*world*c.maxPaths);
        for(uint32_t r=0;r<world;++r) groups[r]=r/groupSize;
        for(uint32_t s=0;s<world;++s) for(uint32_t d=0;d<world;++d) {
            auto* p=&paths[(s*world+d)*c.maxPaths];
            // Physical node of eight ranks; grouped tests use an independent logical partition.
            if(s/8==d/8) p[0]={1,0,UINT32_MAX,s*world+d,s*world+d};
            else p[0]={1,2,UINT32_MAX,world*world+2*s,world*world+2*d+1};
            if(s/8==d/8) p[1]={1,2,UINT32_MAX,world*world+2*s,world*world+2*d+1};
        }
        input.resize(c.tokens*c.width);weights.resize(c.tokens*c.topk);
        routes.resize(c.tokens*c.topk);experts.resize(c.tokens*c.topk);
        expertInput.resize(c.capacity*c.width);expertOutput.resize(expertInput.size());ids.resize(c.capacity);
        output.resize(input.size());
    }
    hep::Memory mem() {
        return {send.data(),recv.data(),accum.data(),counts.data(),matrix.data(),offsets.data(),
            index.data(),mapping.data(),&state,choices.data(),loads.data(),paths.data(),capacities.data(),groups.data()};
    }
};
void Exchange(std::vector<Rank>& ranks) {
    const uint32_t world=ranks.size();
    for(auto& r:ranks) for(uint32_t s=0;s<world;++s)
        std::copy(ranks[s].counts.begin(),ranks[s].counts.end(),r.matrix.begin()+s*(world+3));
    for(auto& r:ranks) hep::Plan(r.c,r.mem());
    for(uint32_t s=0;s<world;++s) for(uint32_t d=0;d<world;++d) {
        auto& src=ranks[s];auto& dst=ranks[d];
        const auto choice=src.choices[s*world+d];
        Check(choice.directBytes+choice.relayBytes==(src.state.error?0:src.counts[d]*hep::Stride(src.c)),"split coverage");
        Check(choice.directBytes%64==0&&choice.relayBytes%64==0,"split alignment");
        const uint64_t bytes=choice.directBytes+choice.relayBytes;
        if(!bytes||s==d) continue;
        const auto* from=src.send.data()+src.offsets[d]*hep::Stride(src.c);
        auto* to=dst.recv.data()+dst.offsets[world+s]*hep::Stride(dst.c);
        std::copy(from,from+choice.directBytes,to);
        std::copy(from+choice.directBytes,from+bytes,to+choice.directBytes);
    }
}
float Hidden(uint32_t source,uint32_t token,uint32_t j,uint32_t epoch) {
    return (source*11+token*3+j+epoch)*0.125F;
}
void Case(uint32_t world,uint32_t groupSize,bool weighted) {
    std::vector<Rank> ranks;
    for(uint32_t r=0;r<world;++r) ranks.emplace_back(r,world,groupSize);
    for(uint32_t epoch=0;epoch<3;++epoch) {
        for(auto& r:ranks) {
            for(uint32_t t=0;t<r.c.tokens;++t) {
                for(uint32_t j=0;j<r.c.width;++j) r.input[t*r.c.width+j]=Hidden(r.c.rank,t,j,epoch);
                for(uint32_t k=0;k<r.c.topk;++k) {
                    const auto i=t*r.c.topk+k;
                    // One epoch concentrates all slots on a single rank, including duplicate experts.
                    r.routes[i]=epoch==1?0:(r.c.rank*3+t+k/2+epoch)%world;
                    r.experts[i]=k%3;r.weights[i]=(k+1)*0.03125F;
                }
            }
            hep::PackDispatch(r.c,r.mem(),r.input.data(),r.routes.data(),r.experts.data(),r.weights.data());
            hep::EndPack(r.c,r.mem(),nullptr);
        }
        Exchange(ranks);
        for(auto& r:ranks) {hep::PackExpand(r.c,r.mem());hep::EndPack(r.c,r.mem(),nullptr);}
        Exchange(ranks);
        uint64_t actualExperts=0;
        for(auto& r:ranks) {
            hep::Expand(r.c,r.mem(),r.expertInput.data(),r.ids.data(),&r.valid);
            Check(!r.state.error,"dispatch error");actualExperts+=r.valid;
            for(uint64_t i=0;i<r.valid;++i) {
                const auto map=r.mapping[i];
                for(uint32_t j=0;j<r.c.width;++j) {
                    Check(r.expertInput[i*r.c.width+j]==Hidden(map.source,map.token,j,epoch),"dispatch payload");
                    float value=r.expertInput[i*r.c.width+j]*(r.ids[i]+1)+r.c.rank*0.25F;
                    r.expertOutput[i*r.c.width+j]=weighted?value*map.weight:value;
                }
            }
            hep::PackCombine(r.c,r.mem(),r.expertOutput.data(),weighted);
            hep::EndPack(r.c,r.mem(),nullptr);
        }
        Check(actualExperts==world*3*6,"expert slot multiplicity");
        Exchange(ranks);
        for(auto& r:ranks) {hep::PackReturn(r.c,r.mem());hep::EndPack(r.c,r.mem(),nullptr);}
        Exchange(ranks);
        for(auto& r:ranks) {
            hep::Finish(r.c,r.mem(),r.output.data());Check(!r.state.error,"combine error");
            for(uint32_t t=0;t<r.c.tokens;++t) for(uint32_t j=0;j<r.c.width;++j) {
                double expected=0;
                for(uint32_t k=0;k<r.c.topk;++k) {
                    const auto i=t*r.c.topk+k;
                    expected+=(double(r.input[t*r.c.width+j])*(r.experts[i]+1)+r.routes[i]*0.25)*r.weights[i];
                }
                Check(std::abs(r.output[t*r.c.width+j]-expected)<1e-4,"combine independent oracle");
            }
        }
    }
    std::printf("CORE_PASS world=%u group_size=%u weighted=%u\n",world,groupSize,weighted);
}
void Schedules() {
    for(uint32_t world:{2U,3U,8U,17U,32U,64U,128U}) {
        std::vector<std::vector<int>> schedules;
        for(uint32_t r=0;r<world;++r) schedules.push_back(hep::Schedule(r,world));
        for(uint32_t r=0;r<world;++r) {
            std::vector<uint32_t> seen(world);
            for(uint32_t round=0;round<schedules[r].size();++round) {
                const int peer=schedules[r][round];
                if(peer<0) continue;
                Check(uint32_t(peer)!=r&&uint32_t(peer)<world,"invalid schedule peer");
                Check(schedules[peer][round]==int(r),"pair rounds must be reciprocal");
                ++seen[peer];
            }
            for(uint32_t p=0;p<world;++p) Check(seen[p]==(p==r?0U:1U),"each peer exactly once");
        }
    }
    std::puts("SCHEDULE_PASS even/odd/EP32/EP128");
}
void Budget() {
    Rank r(0,16,8);
    const auto pitch=r.c.world+3;
    r.matrix[1]=8;
    hep::Plan(r.c,r.mem());
    Check(r.choices[1].relayBytes>0,"idle L1 must be available in EP8 physical node");
    r.matrix[r.c.world+1]=hep::Stride(r.c)*100;
    hep::Plan(r.c,r.mem());
    Check(r.choices[1].relayBytes==0,"background TX must suppress optional L1");
    r.matrix[r.c.world+1]=0;
    r.matrix[8]=100; // Mandatory cross-node traffic on the same source L1 TX.
    hep::Plan(r.c,r.mem());
    Check(r.choices[1].relayBytes==0,"cross-node base traffic must suppress optional L1");
    Check(r.loads[16*16+2*8+1]==100*hep::Stride(r.c),"destination RX load cannot be overwritten");
    r.matrix[8]=0;
    r.matrix[pitch+16+2]=100*hep::Stride(r.c);
    hep::Plan(r.c,r.mem());
    Check(r.choices[1].relayBytes==0,"background RX must suppress optional L1");
    Rank h(0,8,8);
    h.paths[3+1]={1,1,2,2,2*8+1};
    h.paths[3+2]={1,1,3,3,3*8+1};
    h.matrix[1]=8;
    hep::Plan(h.c,h.mem());
    Check(h.choices[1].path==1,"first idle helper selected");
    h.matrix[2*(8+3)+1]=100;
    hep::Plan(h.c,h.mem());
    Check(h.choices[1].path==2,"busy helper must be replaced by another helper");
    std::puts("BUDGET_PASS idle/background/cross-node TX/RX/dynamic-helper");
}
void Invalid() {
    std::vector<Rank> ranks;
    for(uint32_t r=0;r<8;++r) ranks.emplace_back(r,8,4,1);
    for(auto& r:ranks) {
        std::fill(r.routes.begin(),r.routes.end(),0);
        hep::PackDispatch(r.c,r.mem(),r.input.data(),r.routes.data(),r.experts.data(),r.weights.data());
        hep::EndPack(r.c,r.mem(),nullptr);
    }
    Exchange(ranks);
    for(auto& r:ranks) Check(r.state.error==hep::Capacity,"capacity error must propagate globally");
    Rank r(0,8,4);r.routes[0]=8;
    hep::PackDispatch(r.c,r.mem(),r.input.data(),r.routes.data(),r.experts.data(),r.weights.data());
    Check(r.state.error==hep::BadRoute,"invalid expert rank");
    r.state.error=0;
    const uint64_t invalidBackground[]={UINT64_MAX,0};
    hep::EndPack(r.c,r.mem(),invalidBackground);
    Check(r.state.error==hep::BadRoute,"negative background bytes rejected");
    Check(hep::Time(UINT64_MAX,1)==UINT64_MAX,"planner score saturates instead of wrapping");
}
}
int main() {
    try {
        for(uint32_t world:{2U,3U,8U,17U,32U,64U,128U}) {
            Case(world,1,false);Case(world,world<8?2:8,false);
        }
        Case(8,4,true);Case(8,2,false);Invalid();Budget();Schedules();
        std::puts("CPU_SUITE PASS (routing/planning only; no hardware execution)");
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"CPU_FAIL %s\n",e.what());return 1;}
}
