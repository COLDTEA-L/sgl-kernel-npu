#include "core.h"
#include "schedule.h"
#ifdef HEP_TEST_COMPACT_PLAN
#include "fast_plan_topology.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void Check(bool ok,const char* why) {if(!ok) throw std::runtime_error(why);}
struct Rank {
    hep::Config c;
    std::vector<uint8_t> send,recv,accum;
    std::vector<uint64_t> counts,matrix,offsets,loads;
    std::vector<uint32_t> index,groups,nodes,capacities;
    std::vector<hep::Mapping> mapping;
    std::vector<hep::Choice> choices;
    std::vector<hep::Path> paths;
    hep::State state{};
    std::vector<float> input,weights,expertInput,expertOutput,output;
    std::vector<int32_t> routes,experts,ids;
    uint64_t valid=0;
    Rank(uint32_t rank,uint32_t world,uint32_t groupSize,uint32_t capacity=0,uint32_t width=7,
         uint32_t dispatchType=hep::Fp32,uint32_t combineType=hep::Fp32,uint32_t tokenCount=3)
        : c{rank,world,tokenCount,width,6,capacity?capacity:world*tokenCount*6,3,world*world+2*world,dispatchType,combineType} {
        send.resize(c.capacity*std::max(hep::Stride(c),hep::CombineStride(c)));recv.resize(send.size());
        accum.resize(c.capacity*hep::AccumStride(c));
        counts.resize(hep::CountPitch(c));matrix.resize(world*hep::CountPitch(c));offsets.resize(2*world);
        loads.resize(c.resources);index.resize(world*c.tokens);groups.resize(world);nodes.resize(world);
        capacities.resize(c.resources,1000);mapping.resize(c.capacity);choices.resize(world*world);
        paths.resize(world*world*c.maxPaths);
        for(uint32_t r=0;r<world;++r) {groups[r]=r/groupSize;nodes[r]=r/8;}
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
            index.data(),mapping.data(),&state,choices.data(),loads.data(),paths.data(),capacities.data(),groups.data(),nodes.data()};
    }
};
void Exchange(std::vector<Rank>& ranks,bool multipath=true,bool planOnly=false) {
    const uint32_t world=ranks.size();
    for(auto& r:ranks) for(uint32_t s=0;s<world;++s)
        std::copy(ranks[s].counts.begin(),ranks[s].counts.end(),r.matrix.begin()+s*hep::CountPitch(r.c));
    for(auto& r:ranks) {
#ifdef HEP_TEST_COMPACT_PLAN
        const auto topology=hep::BuildFastTopology(r.c,r.paths.data(),r.nodes.data(),r.capacities.data());
        hep::FastWork work{};
        hep::PlanConfigured(r.c,r.mem(),multipath&&hep::NeedsMultipath(r.state.phase),&topology,&work);
#else
        hep::Plan(r.c,r.mem(),multipath&&hep::NeedsMultipath(r.state.phase));
#endif
    }
    for(uint32_t s=0;s<world;++s) for(uint32_t d=0;d<world;++d) {
        auto& src=ranks[s];auto& dst=ranks[d];
        const auto choice=hep::PayloadChoice(src.choices[s*world+d],planOnly);
        if(planOnly) Check(choice.relayBytes==0&&choice.path==0,"plan-only must publish direct");
        if(!hep::NeedsMultipath(src.state.phase)) Check(choice.relayBytes==0,"direct stage must not select alternate");
        Check(choice.directBytes+choice.relayBytes==(src.state.error?0:src.counts[d]*hep::WireStride(src.c,src.state.phase)),"split coverage");
        Check(choice.directBytes%64==0&&choice.relayBytes%64==0,"split alignment");
        const uint64_t bytes=choice.directBytes+choice.relayBytes;
        if(!bytes) continue; // CPU emulates CCU local copy as well as remote writes.
        const auto* from=src.send.data()+src.offsets[d]*hep::WireStride(src.c,src.state.phase);
        auto* to=dst.recv.data()+dst.offsets[world+s]*hep::WireStride(dst.c,dst.state.phase);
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
float RoundCombine(float x,uint32_t type) {
    return type==hep::Bf16?hep::FloatFromBits(uint32_t(hep::ToBf16(x))<<16):x;
}
float ExpertValue(uint32_t source,uint32_t token,uint32_t expert,uint32_t destination,uint32_t j) {
    return (float(source)*.017F-float(token)*.023F+float(expert)*.11F-float(destination)*.007F)*(j%5+1);
}
void DTypes(uint32_t world,uint32_t groupSize,uint32_t width,uint32_t dispatchType,uint32_t combineType,bool weighted=false) {
    std::vector<Rank> ranks;
    for(uint32_t r=0;r<world;++r) ranks.emplace_back(r,world,groupSize,0,width,dispatchType,combineType);
    std::vector<std::vector<uint8_t>> source(world),scale(world),expanded(world),outScale(world),expert(world),output(world);
    for(uint32_t epoch=0;epoch<2;++epoch) {
    for(auto& r:ranks) {
        auto id=r.c.rank;
        source[id].resize(r.c.tokens*hep::DispatchBytes(r.c));
        scale[id].resize(r.c.tokens*hep::ScaleBytes(r.c));
        expanded[id].resize(r.c.capacity*hep::DispatchBytes(r.c));
        outScale[id].resize(r.c.capacity*hep::ScaleBytes(r.c));
        expert[id].resize(uint64_t(r.c.capacity)*width*hep::TypeBytes(combineType));
        output[id].resize(uint64_t(r.c.tokens)*width*hep::TypeBytes(combineType));
        // Transport must preserve every bit, including FP8 signed zero and NaN encodings.
        for(uint32_t i=0;i<source[id].size();++i) source[id][i]=uint8_t(i+id*37+epoch);
        for(uint32_t i=0;i<scale[id].size();++i) scale[id][i]=uint8_t(i+id*11+epoch);
        for(uint32_t t=0;t<r.c.tokens;++t) for(uint32_t k=0;k<r.c.topk;++k) {
            auto i=t*r.c.topk+k;
            r.routes[i]=(id*3+t+k/2+epoch)%world;r.experts[i]=k%3;r.weights[i]=float(k+1)*.03125F;
        }
        hep::PackDispatch(r.c,r.mem(),source[id].data(),r.routes.data(),r.experts.data(),r.weights.data(),scale[id].data());
        hep::EndPack(r.c,r.mem(),nullptr);
    }
    Exchange(ranks);
    for(auto& r:ranks) {hep::PackExpand(r.c,r.mem());hep::EndPack(r.c,r.mem(),nullptr);}
    Exchange(ranks);
    for(auto& r:ranks) {
        auto id=r.c.rank;
        hep::Expand(r.c,r.mem(),expanded[id].data(),r.ids.data(),&r.valid,outScale[id].data());
        Check(!r.state.error,"mixed dtype dispatch error");
        for(uint32_t row=0;row<r.valid;++row) {
            const auto map=r.mapping[row];
            auto bytes=hep::DispatchBytes(r.c),scales=hep::ScaleBytes(r.c);
            Check(std::equal(expanded[id].begin()+row*bytes,expanded[id].begin()+(row+1)*bytes,
                             source[map.source].begin()+map.token*bytes),"dispatch raw payload bit preservation");
            if(scales) Check(std::equal(outScale[id].begin()+row*scales,outScale[id].begin()+(row+1)*scales,
                             scale[map.source].begin()+map.token*scales),"MX scale follows each token/expert row");
            for(uint32_t j=0;j<width;++j)
                hep::StoreNumber(expert[id].data(),uint64_t(row)*width+j,combineType,
                    ExpertValue(map.source,map.token,map.expert,id,j)*(weighted?map.weight:1.0F));
        }
        hep::PackCombine(r.c,r.mem(),expert[id].data(),weighted);hep::EndPack(r.c,r.mem(),nullptr);
    }
    Exchange(ranks);
    for(auto& r:ranks) {hep::PackReturn(r.c,r.mem());hep::EndPack(r.c,r.mem(),nullptr);}
    Exchange(ranks);
    for(auto& r:ranks) {
        hep::Finish(r.c,r.mem(),output[r.c.rank].data());Check(!r.state.error,"mixed dtype combine error");
        for(uint32_t t=0;t<r.c.tokens;++t) for(uint32_t j=0;j<width;++j) {
            std::vector<float> primary(world,0);
            for(uint32_t d=0;d<world;++d) {
                bool seen=false;float local=0;uint32_t target=world;
                for(uint32_t k=0;k<r.c.topk;++k) {
                    const auto i=t*r.c.topk+k;
                    if(target==world&&uint32_t(r.routes[i])/groupSize==d/groupSize) target=r.routes[i];
                    if(uint32_t(r.routes[i])==d) {
                        seen=true;
                        const float y=ExpertValue(r.c.rank,t,r.experts[i],d,j);
                        local+=weighted?RoundCombine(y*r.weights[i],combineType):RoundCombine(y,combineType)*r.weights[i];
                    }
                }
                if(seen) {
                    if(d/groupSize==r.c.rank/groupSize) target=r.c.rank;
                    primary[target]+=RoundCombine(local,combineType);
                }
            }
            float result=0;
            for(auto value:primary) result+=RoundCombine(value,combineType);
            result=RoundCombine(result,combineType);
            const float actual=hep::LoadNumber(output[r.c.rank].data(),uint64_t(t)*width+j,combineType);
            Check(std::abs(actual-result)<1e-5,"independent hierarchical rounding oracle");
        }
    }
    }
    std::printf("DTYPE_PASS world=%u group=%u width=%u dispatch=%u combine=%u bytes=%lu/%lu\n",
        world,groupSize,width,dispatchType,combineType,hep::Stride(ranks[0].c),hep::CombineStride(ranks[0].c));
}
void Bf16Bits() {
    Check(hep::ToBf16(hep::FloatFromBits(0x3f808000))==0x3f80,"BF16 tie rounds down to even");
    Check(hep::ToBf16(hep::FloatFromBits(0x3f818000))==0x3f82,"BF16 tie rounds up to even");
    Check(hep::ToBf16(hep::FloatFromBits(0x80000000))==0x8000,"BF16 signed zero");
    Check(hep::ToBf16(hep::FloatFromBits(0x7f800000))==0x7f80,"BF16 infinity");
    Check((hep::ToBf16(hep::FloatFromBits(0x7f800001))&0x7f)==0x40,"BF16 NaN cannot become infinity");
    for(uint32_t b=0;b<65536;++b) {
        if((b&0x7fff)>0x7f80) continue;
        Check(hep::ToBf16(hep::FloatFromBits(b<<16))==b,"all non-NaN BF16 encodings round trip");
    }
    Rank r(0,8,4,0,5120,hep::Fp8E4m3,hep::Bf16);
    Check(hep::ScaleBytes(r.c)==160&&hep::Stride(r.c)==5376&&hep::CombineStride(r.c)==10304,
          "FP8+MX scales and BF16 use distinct actual wire sizes");
    hep::PackDispatch(r.c,r.mem(),r.input.data(),r.routes.data(),r.experts.data(),r.weights.data());
    Check(r.state.error==hep::BadRoute,"FP8 without scales rejected");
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
    const auto pitch=hep::CountPitch(r.c);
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
    Rank h(0,8,8,512);
    h.paths[3+1]={1,1,2,2,2*8+1};
    h.paths[3+2]={1,1,3,3,3*8+1};
    h.matrix[1]=100;
    hep::Plan(h.c,h.mem());
    Check(h.choices[1].path==1,"first idle helper selected");
    h.matrix[2*hep::CountPitch(h.c)+1]=60;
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
void StagePolicy() {
    Rank mixed(0,32,8);
    const int32_t destinations[]={9,10,1,2,17,18};
    for(uint32_t t=0;t<mixed.c.tokens;++t)
        std::copy(destinations,destinations+6,mixed.routes.begin()+t*6);
    hep::PackDispatch(mixed.c,mixed.mem(),mixed.input.data(),mixed.routes.data(),
        mixed.experts.data(),mixed.weights.data());
    Check(!mixed.state.error,"mixed EP32 primary placement error");
    for(uint32_t d=0;d<32;++d)
        Check(mixed.counts[d]==((d==0||d==9||d==17)?mixed.c.tokens:0),
            "EP32 must retain own-group copy and deduplicate each remote group");
    Rank r(0,8,8);
    r.matrix[1]=8;
    for(uint32_t stage=0;stage<4;++stage) {
        r.state.phase=stage;
        std::fill(r.loads.begin(),r.loads.end(),12345);
        hep::Plan(r.c,r.mem(),hep::NeedsMultipath(stage));
        const auto split=r.choices[1];
        Check(split.directBytes+split.relayBytes==8*hep::WireStride(r.c,stage),"stage split coverage");
        Check((split.relayBytes>0)==(stage==1||stage==2),"only fanout/gather may use alternate");
        if(stage==0||stage==3) Check(r.loads[0]==12345,"direct stage must skip resource model");
        hep::Plan(r.c,r.mem(),false);
        Check(r.choices[1].relayBytes==0,"force direct policy");
    }
    Rank remote(0,16,8);
    std::vector<uint32_t> nodes(16);
    for(uint32_t i=0;i<16;++i) nodes[i]=i/8;
    auto mem=remote.mem();mem.nodes=nodes.data();
    remote.matrix[1]=8;remote.matrix[8*hep::CountPitch(remote.c)+9]=8;
    remote.state.phase=hep::DispatchExpand;
    hep::Plan(remote.c,mem,true);
    Check(remote.choices[1].relayBytes>0,"own node planning");
    Check(remote.choices[8*16+9].relayBytes==0,"do not plan another physical node");
    std::puts("STAGE_POLICY_PASS dispatch=stage2 combine=stage1 direct_fallback=1");
}
void HotPaths(uint32_t world,uint32_t dtype,bool busy,bool direct) {
    std::vector<Rank> ranks;
    std::vector<std::vector<uint8_t>> payload(world),scales(world),expanded(world),
        outScales(world),expert(world),output(world);
    const uint64_t background[2]={busy?1ULL<<30:0,busy?1ULL<<30:0};
    for(uint32_t s=0;s<world;++s) {
        ranks.emplace_back(s,world,8,0,65,dtype,hep::Bf16);
        auto& r=ranks.back();const auto c=r.c;
        payload[s].resize(c.tokens*hep::DispatchBytes(c),uint8_t(s+17));
        scales[s].resize(c.tokens*hep::ScaleBytes(c),127);
        expanded[s].resize(c.capacity*hep::DispatchBytes(c));
        outScales[s].resize(c.capacity*hep::ScaleBytes(c));
        expert[s].resize(c.capacity*c.width*2);
        output[s].resize(c.tokens*c.width*2);
        std::fill(r.routes.begin(),r.routes.end(),0);
        std::fill(r.weights.begin(),r.weights.end(),.125F);
        hep::PackDispatch(c,r.mem(),payload[s].data(),r.routes.data(),r.experts.data(),
            r.weights.data(),scales[s].data());
        hep::EndPack(c,r.mem(),background);
        // Source need not be an expert. Other physical nodes still send just
        // one copy per token to the selected primary (rank 0) on node 0.
        const uint32_t owner=s<8?s:0;
        for(uint32_t d=0;d<world;++d)
            Check(r.counts[d]==(d==owner?c.tokens:0),"hot primary placement");
    }
    Exchange(ranks,!direct);
    for(auto& r:ranks) {
        Check(r.state.relayFlows==0,"primary stays direct");
        hep::PackExpand(r.c,r.mem());hep::EndPack(r.c,r.mem(),background);
    }
    Exchange(ranks,!direct);
    uint64_t dispatchFlows=0,combineFlows=0;
    for(auto& r:ranks) {
        auto s=r.c.rank;dispatchFlows+=r.state.relayFlows;
        for(uint32_t d=0;d<world;++d) if(r.choices[s*world+d].relayBytes) {
            Check(s>0&&s<8&&d==0,"hot dispatch must split local source to expert");
            Check(r.choices[s*world+d].path==1,"hot dispatch uses synthetic L1");
        }
        hep::Expand(r.c,r.mem(),expanded[s].data(),r.ids.data(),&r.valid,outScales[s].data());
        Check(!r.state.error&&r.valid==(s==0?world*r.c.tokens*r.c.topk:0),"hot expert multiplicity");
        for(uint64_t row=0;row<r.valid;++row) {
            const auto map=r.mapping[row];const auto bytes=hep::DispatchBytes(r.c),scale=hep::ScaleBytes(r.c);
            Check(map.primary==(map.source<8?map.source:0),"hot mapping keeps source-owned local primary");
            Check(std::equal(expanded[s].begin()+row*bytes,expanded[s].begin()+(row+1)*bytes,
                payload[map.source].begin()+map.token*bytes),"hot payload bits");
            if(scale) Check(std::equal(outScales[s].begin()+row*scale,outScales[s].begin()+(row+1)*scale,
                scales[map.source].begin()+map.token*scale),"hot scales");
            for(uint32_t j=0;j<r.c.width;++j) hep::StoreNumber(expert[s].data(),row*r.c.width+j,hep::Bf16,1);
        }
        hep::PackCombine(r.c,r.mem(),expert[s].data(),false);hep::EndPack(r.c,r.mem(),background);
    }
    Exchange(ranks,!direct);
    for(auto& r:ranks) {
        const auto s=r.c.rank;
        combineFlows+=r.state.relayFlows;
        for(uint32_t d=0;d<world;++d) if(r.choices[s*world+d].relayBytes)
            Check(s==0&&d>0&&d<8&&r.choices[s*world+d].path==1,"hot combine must split expert to local source");
        hep::PackReturn(r.c,r.mem());hep::EndPack(r.c,r.mem(),background);
    }
    combineFlows-=dispatchFlows;
    Check((dispatchFlows>0)==(!busy&&!direct),"hot dispatch L1 admission/budget/direct");
    Check((combineFlows>0)==(!busy&&!direct),"hot combine L1 admission/budget/direct");
    Exchange(ranks,!direct);
    for(auto& r:ranks) {
        hep::Finish(r.c,r.mem(),output[r.c.rank].data());
        Check(!r.state.error,"hot combine error");
        for(uint32_t i=0;i<r.c.tokens*r.c.width;++i)
            Check(hep::LoadNumber(output[r.c.rank].data(),i,hep::Bf16)==.75F,"hot independent sum");
    }
    std::printf("HOT_PATH_PASS world=%u dtype=%u busy=%u direct=%u dispatch_flows=%lu combine_flows=%lu\n",
        world,dtype,busy,direct,dispatchFlows,combineFlows);
}
int main(int argc,char** argv) {
    try {
        const bool legacy=argc>1&&std::string(argv[1])=="--legacy-fp32";
        if(legacy) for(uint32_t world:{2U,3U,8U,17U,32U,64U,128U}) {
            Case(world,1,false);Case(world,world<8?2:8,false);
        }
        Invalid();Budget();Schedules();Bf16Bits();StagePolicy();
        for(uint32_t world:{8U,32U}) for(uint32_t dtype:{hep::Bf16,hep::Fp8E4m3}) {
            HotPaths(world,dtype,false,false);HotPaths(world,dtype,true,false);HotPaths(world,dtype,false,true);
        }
        for(uint32_t world:{2U,3U,8U,17U,32U,64U,128U})
            DTypes(world,world<8?2:8,65,hep::Bf16,hep::Bf16);
        for(uint32_t d:{hep::Bf16,hep::Fp8E4m3}) {
            DTypes(8,4,65,d,hep::Bf16);DTypes(32,8,128,d,hep::Bf16);
        }
        if(legacy) for(uint32_t d:{hep::Fp32,hep::Bf16,hep::Fp8E4m3})
            for(uint32_t c:{hep::Fp32,hep::Bf16}) DTypes(8,4,65,d,c);
        for(uint32_t width:{7U,32U,64U,129U}) DTypes(8,2,width,hep::Fp8E4m3,hep::Bf16);
        DTypes(8,4,128,hep::Fp8E4m3,hep::Bf16,true);
        DTypes(32,8,65,hep::Bf16,hep::Bf16,true);
        std::puts("CPU_SUITE PASS (routing/planning only; no hardware execution)");
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"CPU_FAIL %s\n",e.what());return 1;}
}
