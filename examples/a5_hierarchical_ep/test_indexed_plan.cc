// Reuse the independent legacy scalar reference and topology fixtures. Its
// main is not run: this suite compares new worker code against that reference.
#define main hep_scalar_reference_main
#include "test_core.cc"
#undef main
#include "indexed_plan.h"
#include "execution_schedule.h"
#include <array>
#include <map>
#include <cstring>

namespace {
struct Scratch {
    std::vector<uint8_t> indexed;hep::IndexedPlan plan{};hep::Work active{};
    std::vector<uint32_t> task,head,tail,next;
    explicit Scratch(uint32_t n):task(n),head(n),tail(n),next(n) {}
    hep::Work base() {return {task.data(),head.data(),tail.data(),next.data(),0};}
    hep::Work work() {return active.task?active:base();}
    void dispatch(hep::Config c,hep::Memory m,const int32_t* ranks,const int32_t* experts,const float* weights,bool scales,uint32_t cores,bool single=false) {
        indexed.resize(hep::IndexedLayout(c).bytes);plan=hep::IndexedMemory(c,reinterpret_cast<uint64_t>(indexed.data()));active=base();
        for(uint32_t k=cores;k-->0;) hep::CountPrimary(c,m,plan,ranks,experts,weights,scales,k,cores,single);
        hep::PrefixMeta(c,m,plan,cores,single?hep::DispatchExpand:hep::DispatchPrimary);plan.sizes[2]=m.state->packed;
        for(uint32_t k=cores;k-->0;) hep::EmitPrimary(c,m,base(),plan,ranks,experts,weights,k,cores,single);
    }
    void fanout(hep::Config c,hep::Memory m,uint32_t cores) {
        active=base();plan.sizes[0]=m.state->received;
        for(uint32_t k=0;k<cores;++k) hep::CountFanout(c,m,plan,k,cores);
        hep::PrefixMeta(c,m,plan,cores,hep::DispatchExpand);
        for(uint32_t k=cores;k-->0;) hep::EmitFanout(c,m,base(),plan,k,cores);
    }
    void experts(hep::Config c,hep::Memory m,int32_t* ids,uint64_t* valid,bool scales,uint32_t cores) {
        active=base();plan.sizes[1]=m.state->received;
        for(uint32_t k=cores;k-->0;) hep::CountExperts(c,m,plan,scales,k,cores);
        hep::PrefixMeta(c,m,plan,cores,hep::DispatchExpand,true);*valid=m.state->experts;
        for(uint32_t k=0;k<cores;++k) hep::EmitExperts(c,m,base(),plan,ids,k,cores);
    }
    void reverse(hep::Config c,hep::Memory m,bool secondary,const uint64_t* cache,uint32_t cores) {
        hep::BeginReverse(c,m,plan,secondary,cache,17,17);
        const auto map=secondary?plan.secondary:plan.primary;active=hep::ReverseWork(base(),map);
        for(uint32_t k=cores;k-->0;) hep::EmitReverse(c,m,base(),map,k,cores);
    }
    void final() {active=hep::ReverseWork(base(),plan.final);}
};
void Packed(Rank& a,Rank& b) {
    Check(a.state.error==b.state.error,"parallel error mismatch");
    Check(a.state.packed==b.state.packed&&a.counts==b.counts,"parallel counts mismatch");
    const auto bytes=a.state.packed*hep::WireStride(a.c,a.state.phase);
    if(a.state.phase<hep::CombinePrimary) {
        Check(!(bytes?std::memcmp(a.send.data(),b.send.data(),bytes):0),"indexed dispatch packed order");return;
    }
    // Reverse caches preserve token/peer semantics, but may reorder distinct
    // tokens within a peer compared with the legacy first-seen hash grouping.
    auto records=[](Rank& r) {
        std::map<std::array<uint32_t,3>,std::vector<uint8_t>> result;
        for(uint64_t i=0;i<r.state.packed;++i) {
            auto* row=r.send.data()+i*hep::CombineStride(r.c);const auto h=hep::Read(hep::Head(row));
            const auto key=std::array<uint32_t,3>{h.source,h.token,h.primary};
            Check(result.emplace(key,std::vector<uint8_t>(row+sizeof(h),row+hep::CombineStride(r.c))).second,"duplicate reverse group");
        }
        return result;
    };
    Check(records(a)==records(b),"indexed combine grouping/payload mismatch");
}
void CachedExchange(std::vector<Rank>& ranks,const std::vector<std::vector<uint64_t>>& cache,bool multipath=true) {
    auto world=ranks.size();
    for(auto& r:ranks) {
        hep::RestoreCounts(r.c,r.mem(),cache[r.c.rank].data(),17,17);
        Check(!r.state.error,"valid transpose rejected");
        for(uint32_t s=0;s<world;++s) {
            for(uint32_t d=0;d<world;++d)
                Check(r.matrix[s*hep::CountPitch(r.c)+d]==ranks[s].counts[d],"cached transpose != actual counts");
            for(uint32_t k=0;k<3;++k) r.matrix[s*hep::CountPitch(r.c)+world+k]=ranks[s].counts[world+k];
        }
        hep::Plan(r.c,r.mem(),multipath&&hep::NeedsMultipath(r.state.phase));
    }
    for(auto& src:ranks) for(auto& dst:ranks) {
        const auto choice=src.choices[src.c.rank*world+dst.c.rank];
        const auto bytes=choice.directBytes+choice.relayBytes;
        auto* input=src.send.data()+src.offsets[dst.c.rank]*hep::WireStride(src.c,src.state.phase);
        auto* output=dst.recv.data()+dst.offsets[world+src.c.rank]*hep::WireStride(dst.c,dst.state.phase);
        std::copy(input,input+bytes,output);
    }
}
void ParallelCase(uint32_t world,uint32_t group,uint32_t width,uint32_t dtype,uint32_t cores,bool weighted,bool signedWeights=false,uint32_t ragged=0,uint32_t tokenCount=3,bool single=false) {
    std::vector<Rank> ref,actual;std::vector<Scratch> scratch;
    for(uint32_t r=0;r<world;++r) {
        ref.emplace_back(r,world,group,0,width,dtype,hep::Bf16,tokenCount);
        actual.emplace_back(r,world,group,0,width,dtype,hep::Bf16,tokenCount);
        scratch.emplace_back(actual.back().c.capacity);
        if(single) Check(hep::SingleGroupEligible(world,actual.back().groups.data(),actual.back().nodes.data(),true),"single-group test topology");
    }
    std::vector<std::vector<uint8_t>> source(world),scales(world),outRef(world),outActual(world),
        scaleRef(world),scaleActual(world),expert(world),finalRef(world),finalActual(world);
    std::vector<std::vector<uint64_t>> first(world),second(world);
    for(uint32_t epoch=0;epoch<3;++epoch) {
        const bool multipath=!ragged||epoch%2; // reused arena: direct -> multi -> direct
        for(uint32_t id=0;id<world;++id) {
            auto& a=actual[id];auto& r=ref[id];auto c=a.c;if(ragged) c.tokens=ragged==2?0:(id+epoch)%4;
            r.state=hep::State{};a.state=hep::State{};
            for(uint32_t t=0;t<c.tokens;++t) for(uint32_t k=0;k<c.topk;++k) {
                auto i=t*c.topk+k;
                r.routes[i]=a.routes[i]=epoch==1?0:(id*3+t+(epoch==2?k:k/2)+epoch)%world;
                r.experts[i]=a.experts[i]=k%3;r.weights[i]=a.weights[i]=(k+1)*.03125F*(signedWeights&&k%2?-1.0F:1.0F);
            }
            source[id].resize(c.tokens*hep::DispatchBytes(c));scales[id].resize(c.tokens*hep::ScaleBytes(c));
            for(uint32_t i=0;i<source[id].size();++i) source[id][i]=uint8_t(i+id*31+epoch);
            for(uint32_t i=0;i<scales[id].size();++i) scales[id][i]=uint8_t(i*3+id+epoch);
            hep::PackDispatch(c,r.mem(),source[id].data(),r.routes.data(),r.experts.data(),r.weights.data(),scales[id].data());
            scratch[id].dispatch(c,a.mem(),a.routes.data(),a.experts.data(),a.weights.data(),!scales[id].empty(),cores,single);
            for(uint32_t core=cores;core-->0;) hep::CopyDispatch(c,a.mem(),scratch[id].work(),source[id].data(),scales[id].data(),core,cores);
            hep::EndPack(c,r.mem(),nullptr);hep::EndPack(c,a.mem(),nullptr);if(!single) Packed(r,a);
        }
        Exchange(ref,multipath);if(!single) Exchange(actual,multipath);
        for(uint32_t id=0;id<world;++id) {
            auto& a=actual[id];auto& r=ref[id];first[id]=a.matrix;
            hep::PackExpand(r.c,r.mem());
            if(!single) {
                scratch[id].fanout(a.c,a.mem(),cores);
                for(uint32_t core=0;core<cores;++core) hep::CopyFanout(a.c,a.mem(),scratch[id].work(),core,cores);
            }
            hep::EndPack(r.c,r.mem(),nullptr);hep::EndPack(a.c,a.mem(),nullptr);Packed(r,a);
        }
        Exchange(ref,multipath);Exchange(actual,multipath);
        for(uint32_t id=0;id<world;++id) {
            auto& a=actual[id];auto& r=ref[id];auto c=a.c;second[id]=a.matrix;
            outRef[id].resize(c.capacity*hep::DispatchBytes(c));outActual[id].resize(outRef[id].size());
            scaleRef[id].resize(c.capacity*hep::ScaleBytes(c));scaleActual[id].resize(scaleRef[id].size());
            hep::Expand(c,r.mem(),outRef[id].data(),r.ids.data(),&r.valid,scaleRef[id].data());
            scratch[id].experts(c,a.mem(),a.ids.data(),&a.valid,!scaleActual[id].empty(),cores);
            for(uint32_t core=cores;core-->0;) {
                hep::CopyExpertPart(c,a.mem(),scratch[id].work(),outActual[id].data(),hep::DispatchBytes(c),0,core,cores);
                hep::CopyExpertPart(c,a.mem(),scratch[id].work(),scaleActual[id].data(),hep::ScaleBytes(c),hep::DispatchBytes(c),core,cores);
            }
            Check(r.valid==a.valid,"expert count mismatch");
            Check(std::equal(outRef[id].begin(),outRef[id].begin()+a.valid*hep::DispatchBytes(c),outActual[id].begin()),"parallel expert payload");
            Check(std::equal(scaleRef[id].begin(),scaleRef[id].begin()+a.valid*hep::ScaleBytes(c),scaleActual[id].begin()),"parallel expert scales");
            Check(!std::memcmp(r.mapping.data(),a.mapping.data(),a.valid*sizeof(hep::Mapping)),"parallel mapping mismatch");
            Check(std::equal(r.ids.begin(),r.ids.begin()+r.valid,a.ids.begin()),"parallel expert ids");
            expert[id].resize(c.capacity*c.width*2);
            for(uint32_t i=0;i<a.valid;++i) for(uint32_t j=0;j<width;++j) {
                const auto map=a.mapping[i];
                hep::StoreNumber(expert[id].data(),uint64_t(i)*width+j,hep::Bf16,
                    ExpertValue(map.source,map.token,map.expert,id,j));
            }
            hep::PackCombine(c,r.mem(),expert[id].data(),weighted);
            scratch[id].reverse(c,a.mem(),false,second[id].data(),cores);
            for(uint32_t core=0;core<cores;++core) hep::ReduceWire(c,a.mem(),scratch[id].work(),expert[id].data(),weighted,false,core,cores);
            // Refresh Combine budget: cached Dispatch fields must not supply it.
            const uint64_t bg[]={epoch==2?uint64_t(1)<<30:0,0};
            hep::EndPack(c,r.mem(),bg);hep::EndPack(c,a.mem(),bg);Packed(r,a);
        }
        Exchange(ref,multipath);CachedExchange(actual,second,multipath);
        for(uint32_t id=0;id<world;++id) {
            auto& a=actual[id];auto& r=ref[id];
            for(uint32_t peer=0;peer<world;++peer) {
                const auto x=r.choices[a.c.rank*world+peer],y=a.choices[a.c.rank*world+peer];
                Check(x.directBytes==y.directBytes&&x.relayBytes==y.relayBytes&&x.path==y.path,"stale budget in cached plan");
            }
            hep::PackReturn(r.c,r.mem());hep::EndPack(r.c,r.mem(),nullptr);
            if(!single) {
                scratch[id].reverse(a.c,a.mem(),true,first[id].data(),cores);
                for(uint32_t core=cores;core-->0;) hep::ReduceWire(a.c,a.mem(),scratch[id].work(),nullptr,false,true,core,cores);
                hep::EndPack(a.c,a.mem(),nullptr);Packed(r,a);
            }
        }
        Exchange(ref,multipath);if(!single) CachedExchange(actual,first,multipath);
        for(uint32_t id=0;id<world;++id) {
            auto& a=actual[id];auto& r=ref[id];auto c=a.c;if(ragged) c.tokens=ragged==2?0:(id+epoch)%4;
            finalRef[id].resize(c.tokens*c.width*2);finalActual[id].resize(finalRef[id].size());
            hep::Finish(c,r.mem(),finalRef[id].data());scratch[id].final();
            hep::ValidateReverseOutput(a.mem(),scratch[id].plan.sizes[2]);
            Check(!a.state.error,"valid reverse output rejected");
            for(uint32_t core=0;core<cores;++core) hep::ReduceFinal(c,a.mem(),scratch[id].work(),finalActual[id].data(),core,cores);
            Check(finalRef[id]==finalActual[id],"parallel combine differs from scalar reference");
        }
    }
    std::printf("INDEXED_CASE_PASS world=%u group=%u width=%u dtype=%u cores=%u weighted=%u single=%u\n",world,group,width,dtype,cores,weighted,single);
}
// Model the same count/control cancellation used by Exchange. This exercises
// the complete reverse preparation -> fresh error -> transport -> final check,
// including the extra cached PayloadOnly return in the two-stage schedule.
void ReverseErrorCases() {
    for(uint32_t world:{2U,8U,32U}) for(bool single:{false,true}) for(bool reuse:{false,true}) {
        if(single&&world>8) continue;
        for(uint32_t badRank=0;badRank<world;++badRank) {
            std::vector<Rank> ranks;std::vector<Scratch> scratch;
            std::vector<std::vector<uint64_t>> cache;
            for(uint32_t id=0;id<world;++id) {
                ranks.emplace_back(id,world,single?world:8,0,7,hep::Fp8E4m3,hep::Bf16);
                auto& r=ranks.back();scratch.emplace_back(r.c.capacity);auto& w=scratch.back();
                w.indexed.resize(hep::IndexedLayout(r.c).bytes);
                w.plan=hep::IndexedMemory(r.c,reinterpret_cast<uint64_t>(w.indexed.data()));
                w.plan.sizes[0]=w.plan.sizes[1]=w.plan.sizes[2]=world;
                cache.emplace_back(world*hep::CountPitch(r.c));
                for(uint32_t s=0;s<world;++s) for(uint32_t d=0;d<world;++d)
                    cache.back()[uint64_t(s)*hep::CountPitch(r.c)+d]=1;
                hep::BeginReverse(r.c,r.mem(),w.plan,false,cache.back().data(),17,17);
                Check(!r.state.error&&r.state.packed==world,"valid reverse before budget injection");
                const uint64_t budget[2]={id==badRank?~uint64_t{0}:0,0};
                hep::EndPack(r.c,r.mem(),budget);
            }
            for(uint32_t phase=0;phase<hep::PayloadStages(single);++phase) {
                if(phase) for(uint32_t id=0;id<world;++id) {
                    auto& r=ranks[id];
                    hep::BeginReverse(r.c,r.mem(),scratch[id].plan,true,cache[id].data(),17,17);
                    Check(r.state.error==hep::BadRoute,"secondary prepare overwrote propagated budget error");
                    hep::EndPack(r.c,r.mem(),nullptr);
                }
                for(auto& r:ranks) {
                    if(reuse) hep::RestoreCounts(r.c,r.mem(),cache[r.c.rank].data(),17,17);
                    for(uint32_t src=0;src<world;++src) {
                        auto* row=r.matrix.data()+uint64_t(src)*hep::CountPitch(r.c);
                        if(!reuse) std::copy(ranks[src].counts.begin(),ranks[src].counts.end(),row);
                        else if(!phase) for(uint32_t j=0;j<3;++j) row[world+j]=ranks[src].counts[world+j];
                    }
                    hep::Plan(r.c,r.mem(),false);
                    Check(r.state.error==hep::BadRoute,"control exchange failed to propagate budget error");
                    for(const auto& choice:r.choices) Check(!choice.directBytes&&!choice.relayBytes,"cancelled payload must be zero");
                }
            }
            for(uint32_t id=0;id<world;++id) {
                auto& r=ranks[id];
                // Exercise zero as well as stale partial receive counters:
                // neither is a valid completeness signal after cancellation.
                r.state.received=id==badRank?0:world/2;
                hep::ValidateReverseOutput(r.mem(),scratch[id].plan.sizes[2]);
                Check(r.state.error==hep::BadRoute,"final row check overwrote propagated budget error");
                Check(r.state.phase==(single?hep::CombinePrimary:hep::CombineReturn),"logical phase numbering changed");
            }
        }
    }
    Rank r(0,8,8);r.state.received=5;
    hep::ValidateReverseOutput(r.mem(),6);
    Check(r.state.error==hep::BadRecord,"successful transport must still reject short return");
    r.state.error=0;hep::ValidateReverseOutput(r.mem(),5);
    Check(!r.state.error,"valid return rejected");
    for(uint64_t error:{uint64_t(hep::BadRoute),uint64_t(hep::Capacity),uint64_t(hep::BadRecord),uint64_t(hep::DeviceTimeout)}) {
        r.state.error=error;hep::ValidateReverseOutput(r.mem(),6);
        Check(r.state.error==error,"final validation must preserve prior errors");
    }
    std::puts("REVERSE_ERROR_PASS single/two_stage/world2_8_32/counts_cached_fresh/all_fault_ranks/sticky_error/short_return (CPU only)");
}
void SingleGroupCases() {
    ReverseErrorCases();
    {
        std::vector<uint32_t> groups(8,7),nodes(8,4);
        Check(hep::SingleGroupEligible(8,groups.data(),nodes.data(),true),"nonzero topology labels");
        nodes[7]=5;Check(!hep::SingleGroupEligible(8,groups.data(),nodes.data(),true),"same group cannot span nodes");
        Rank small(0,8,8,1,65,hep::Fp8E4m3,hep::Bf16);Scratch scratch(1);
        std::fill(small.routes.begin(),small.routes.end(),0);
        scratch.dispatch(small.c,small.mem(),small.routes.data(),small.experts.data(),small.weights.data(),true,4,true);
        Check(small.state.error==hep::Capacity,"single dispatch capacity must fail before emit");
        small.state.error=0;small.routes[0]=-1;
        scratch.dispatch(small.c,small.mem(),small.routes.data(),small.experts.data(),small.weights.data(),true,4,true);
        Check(small.state.error==hep::BadRoute,"single dispatch invalid rank");
    }
    for(uint32_t world:{2U,4U,8U,16U,32U,64U,128U}) {
        std::vector<uint32_t> groups(world),nodes(world);
        for(uint32_t i=0;i<world;++i) groups[i]=nodes[i]=i/8;
        Check(hep::SingleGroupEligible(world,groups.data(),nodes.data(),true)==(world<=8),"multi-node must keep two stages");
        if(world>=8) {
            groups[world-1]=1;
            Check(!hep::SingleGroupEligible(world,groups.data(),nodes.data(),true),"partitioned group must keep two stages");
        }
        Check(!hep::SingleGroupEligible(world,groups.data(),nodes.data(),false),"legacy metadata fallback");
    }
    for(bool single:{false,true}) for(bool reuse:{false,true}) {
        uint32_t gates=0;
        for(uint32_t phase=0;phase<hep::PayloadStages(single);++phase)
            gates+=hep::TransportCommand(reuse,phase)==hep::PayloadOnly?1:2;
        Check(gates==hep::CombineEpochs(single,reuse),"registered combine gate contract");
        Check(2*hep::PayloadStages(single)==hep::DispatchEpochs(single),"registered dispatch gate contract");
    }
    for(uint32_t cores:{1U,2U,4U,8U,16U}) for(uint32_t dtype:{hep::Bf16,hep::Fp8E4m3}) {
        ParallelCase(8,8,65,dtype,cores,false,true,1,3,true);
        ParallelCase(8,8,5120,dtype,cores,false,true,0,3,true);
        ParallelCase(8,8,33,dtype,cores,true,false,2,3,true);
    }
    ParallelCase(2,2,129,hep::Bf16,4,false,true,0,17,true);
    ParallelCase(8,8,65,hep::Fp8E4m3,16,false,true,0,257,true);
    std::puts("SINGLE_GROUP_CPU_PASS exact_two_stage_oracle/bytes/scales/signed_weights/zero/reuse/topology/gates (no NPU execution)");
}
void CacheErrors() {
    Rank r(0,8,4);auto cache=r.matrix;
    cache[hep::CountPitch(r.c)]=7;r.counts[1]=7;
    hep::RestoreCounts(r.c,r.mem(),cache.data(),23,23);
    Check(!r.state.error,"valid count cache");
    r.counts[1]=6;hep::RestoreCounts(r.c,r.mem(),cache.data(),23,23);
    Check(r.state.error==hep::BadRecord,"count drift must fail");
    r.state.error=0;r.counts[1]=7;hep::RestoreCounts(r.c,r.mem(),cache.data(),22,23);
    Check(r.state.error==hep::BadRecord,"stale generation must fail");
    Rank small(0,8,4,1);Scratch w(1);
    std::fill(small.routes.begin(),small.routes.end(),0);
    hep::PrepareDispatch(small.c,small.mem(),w.work(),small.routes.data(),small.experts.data(),small.weights.data(),false);
    Check(small.state.error==hep::Capacity,"parallel capacity error");
    std::puts("COUNT_CACHE_PASS transpose/generation/count-drift/fresh-budget");
}
}
#ifndef HEP_PARALLEL_NO_MAIN
int main() {
    try {
        CacheErrors();
        SingleGroupCases();
        {
            Rank r(0,8,8);Scratch scratch(r.c.capacity);
            std::fill(r.routes.begin(),r.routes.end(),0);r.routes[0]=-1;
            scratch.dispatch(r.c,r.mem(),r.routes.data(),r.experts.data(),r.weights.data(),false,4);
            Check(r.state.error==hep::BadRoute,"indexed invalid route must fail before emit");
            r.state.error=0;
            hep::BeginReverse(r.c,r.mem(),scratch.plan,false,r.matrix.data(),22,23);
            Check(r.state.error==hep::BadRecord,"indexed stale generation");
            r.state.error=0;r.matrix[hep::CountPitch(r.c)]=1;
            hep::BeginReverse(r.c,r.mem(),scratch.plan,false,r.matrix.data(),23,23);
            Check(r.state.error==hep::BadRecord,"indexed reverse count mismatch");
            Rank small(0,8,8,1);Scratch s(1);std::fill(small.routes.begin(),small.routes.end(),0);
            s.dispatch(small.c,small.mem(),small.routes.data(),small.experts.data(),small.weights.data(),false,4);
            Check(small.state.error==hep::Capacity,"indexed capacity must fail before emit");
        }
        for(uint32_t cores:{1U,2U,4U,8U,16U}) for(uint32_t dtype:{hep::Bf16,hep::Fp8E4m3}) {
            ParallelCase(8,4,65,dtype,cores,false);
            ParallelCase(8,8,5120,dtype,cores,true);
            ParallelCase(32,8,129,dtype,cores,false);
        }
        ParallelCase(3,2,7,hep::Bf16,4,false);
        ParallelCase(8,1,32,hep::Fp8E4m3,16,false);
        ParallelCase(8,2,64,hep::Fp8E4m3,8,false);
        for(uint32_t ep:{8U,16U,32U,64U,128U}) for(uint32_t dtype:{hep::Bf16,hep::Fp8E4m3}) {
            ParallelCase(ep,8,65,dtype,4,false,true,1);
            ParallelCase(ep,8,65,dtype,8,false,true,2);
        }
        ParallelCase(8,8,65,hep::Bf16,4,false,true,0,257);
        ParallelCase(8,4,65,hep::Fp8E4m3,16,false,true,0,257);
        ParallelCase(32,8,33,hep::Bf16,8,false,true,0,33);
        std::puts("INDEXED_METADATA_PASS (CPU equivalence; no NPU concurrency execution)");
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"INDEXED_FAIL %s\n",e.what());return 1;}
}

#endif
