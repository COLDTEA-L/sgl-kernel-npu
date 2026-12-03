#include <pto/pto-inst.hpp>
#include <kernel_operator.h>
#define HEP_FN __aicore__ inline
#define HEP_GM __gm__
#define HEP_LOCAL __ubuf__
#define HEP_DEVICE_META 1
#include "device.h"
#include "parallel.h"
#ifndef HEP_VECTOR_PAYLOAD
#define HEP_VECTOR_PAYLOAD 1
#endif
#if HEP_VECTOR_PAYLOAD
#include "payload_pipeline.h"
#endif
#include "self_copy_plan.h"
#include "transport_plan.h"
__aicore__ inline uint64_t HepPlanClock() {
    // Diagnostic boundaries drain pending pipes; reported intervals include
    // boundary overhead. Never convert to us without verified SYS_CNT Hz.
    pipe_barrier(PIPE_ALL);
    return static_cast<uint64_t>(AscendC::GetSystemCycle());
}
#define HEP_PLAN_CLOCK() HepPlanClock()
#include "fast_plan.h"

__aicore__ inline hep::Memory GetMemory(hep::Device d) {
    auto a = d.arena;
    const auto& l = d.layout;
    return hep::Memory{
        reinterpret_cast<__gm__ uint8_t*>(a+l.send), reinterpret_cast<__gm__ uint8_t*>(a+l.recv),
        reinterpret_cast<__gm__ uint8_t*>(a+l.accum), reinterpret_cast<__gm__ uint64_t*>(a+l.counts),
        reinterpret_cast<__gm__ uint64_t*>(a+l.matrix), reinterpret_cast<__gm__ uint64_t*>(a+l.offsets),
        reinterpret_cast<__gm__ uint32_t*>(a+l.index), reinterpret_cast<__gm__ hep::Mapping*>(a+l.mapping),
        reinterpret_cast<__gm__ hep::State*>(a+l.state), reinterpret_cast<__gm__ hep::Choice*>(a+l.choices),
        reinterpret_cast<__gm__ uint64_t*>(a+l.loads), reinterpret_cast<__gm__ hep::Path*>(a+l.paths),
        reinterpret_cast<__gm__ uint32_t*>(a+l.capacities), reinterpret_cast<__gm__ uint32_t*>(a+l.groups), reinterpret_cast<__gm__ uint32_t*>(a+l.nodes)};
}
__aicore__ inline void Flush(uint64_t address) {
    dcci(reinterpret_cast<__gm__ uint8_t*>(address), cache_line_t::ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
    pipe_barrier(PIPE_ALL);
}
__aicore__ inline void WriteSlot(uint64_t address, uint64_t value) {
    // Device-register mappings are not ordinary HBM. Restore the per-slot
    // publication sequence used by the hardware-tested 98ceeef SubmitKernel.
    // Do not batch stores to independently mapped XNs behind one cache flush.
    Flush(address);
    *reinterpret_cast<volatile __gm__ uint64_t*>(address) = value;
    Flush(address);
}
__aicore__ inline __gm__ hep::Metrics* Metrics(hep::Device d) {
    return reinterpret_cast<__gm__ hep::Metrics*>(d.arena+d.layout.metrics);
}
__aicore__ inline void Signal(hep::Device d, uint64_t epoch) {
    WriteSlot(d.xn[hep::Epoch], epoch);
    // Every XN is already published individually. Also order HBM payload
    // visibility before the CKE; the CKE itself uses the same ordered store.
    Flush(d.arena);
    WriteSlot(d.gate, (1ULL<<63)|1ULL);
}
__aicore__ inline bool Await(hep::Device d, uint64_t epoch) {
    const uint64_t limit=d.debugWaitPolls?d.debugWaitPolls:100000000;
    for (uint64_t i=0; i<limit; ++i) {
        Flush(d.xn[hep::Done]);
        if (*reinterpret_cast<volatile __gm__ uint64_t*>(d.xn[hep::Done]) == epoch) {
            Flush(d.arena);
            GetMemory(d).state->sequence=epoch;
            return true;
        }
    }
    if(d.debugWaitPolls) {
        // Snapshot while AIV is still running; do not launch a diagnostic kernel
        // behind the blocked CCU. Progress/epoch are separate debug-only XNs.
        Flush(d.arena);
        hep::WaitTrace trace{GetMemory(d).state->phase,epoch,
            *reinterpret_cast<volatile __gm__ uint64_t*>(d.xn[hep::Done]),
            *reinterpret_cast<volatile __gm__ uint64_t*>(d.xn[hep::CommandMode]),
            *reinterpret_cast<volatile __gm__ uint64_t*>(d.traceXn[0]),
            *reinterpret_cast<volatile __gm__ uint64_t*>(d.traceXn[1]),limit};
        hep::Store(reinterpret_cast<__gm__ hep::WaitTrace*>(d.arena+d.layout.waitTrace),trace);
    }
    GetMemory(d).state->error=hep::DeviceTimeout;
    Flush(d.arena);
    // A timed-out communicator must be terminated/recreated. Do not reuse its
    // slots or claim that pending CCU/remote work has been cancelled.
    return false;
}
__global__ __aicore__ void InitKernel(hep::Device d) {
    if (get_block_idx()) return;
    for (uint32_t i=0;i<hep::XnCount;++i) WriteSlot(d.xn[i],0);
    auto* addresses=reinterpret_cast<__gm__ uint64_t*>(d.arena+d.layout.xnMap);
    for (uint32_t i=0;i<d.config.world*hep::PeerFields;++i) WriteSlot(addresses[i],0);
    if(d.debugWaitPolls) for(uint32_t i=0;i<2;++i) WriteSlot(d.traceXn[i],0);
    Flush(d.arena);
}
extern "C" void hep_init_launch(void* stream, hep::Device d) { InitKernel<<<1,nullptr,stream>>>(d); }

__aicore__ inline hep::Work GetWork(hep::Device d) {
    return {reinterpret_cast<__gm__ uint32_t*>(d.arena+d.layout.tasks),
        reinterpret_cast<__gm__ uint32_t*>(d.arena+d.layout.heads),
        reinterpret_cast<__gm__ uint32_t*>(d.arena+d.layout.tails),
        reinterpret_cast<__gm__ uint32_t*>(d.arena+d.layout.next),0};
}
__aicore__ inline void Barrier(hep::Device d) {
    Flush(d.arena);
    if(get_block_num()>1) AscendC::SyncAll<true>();
    Flush(d.arena);
}
__aicore__ inline __gm__ uint64_t* CacheEpoch(hep::Device d) {
    return reinterpret_cast<__gm__ uint64_t*>(d.arena+d.layout.cacheEpoch);
}
__aicore__ inline __gm__ uint64_t* CountCache(hep::Device d,uint32_t phase) {
    return reinterpret_cast<__gm__ uint64_t*>(d.arena+d.layout.countCache)+
        uint64_t(phase)*d.config.world*hep::CountPitch(d.config);
}
// Only core 0 runs the control/planner path. Other resident cores join Barrier.
// Combine reuses transposed Dispatch counts, with fresh budget/error control.
__aicore__ inline void ExchangeMark(hep::Device d,uint32_t phase,uint32_t boundary) {
    if(!d.profileStages) return;
    auto* t=reinterpret_cast<__gm__ hep::StageTiming*>(d.arena+d.layout.stageTiming);
    // Spare words of the existing per-core ABI, written only by core 0.
    // Seven boundaries per logical phase, all raw SYS_CNT ticks.
    t->value[phase>=hep::CombinePrimary][0][18+(phase%2)*7+boundary]=HepPlanClock();
}
__aicore__ inline bool Exchange(hep::Device d,uint64_t& epoch,uint64_t dispatchEpoch) {
    auto m=GetMemory(d);const auto c=d.config;
    ExchangeMark(d,m.state->phase,0);
    const bool combine=m.state->phase>=hep::CombinePrimary;
    const bool reuse=combine&&d.reuseCounts;
    const uint64_t mode=d.transportMatrix?hep::PayloadOnly:hep::TransportCommand(reuse,uint32_t(m.state->phase)%2);
    if(reuse) {
        hep::RestoreCounts(c,m,CountCache(d,m.state->phase==hep::CombinePrimary?1:0),*CacheEpoch(d),dispatchEpoch);
        ++Metrics(d)->cachedPhases;
    }
    if(mode==hep::FullCounts) {
        hep::CopyBytes(m.matrix+uint64_t(c.rank)*hep::CountPitch(c),m.counts,hep::CountPitch(c)*8ULL);
    } else if(mode==hep::ControlOnly) {
        auto* control=reinterpret_cast<__gm__ uint64_t*>(d.arena+d.layout.control);
        for(uint32_t i=0;i<8;++i) control[i]=0;
        control[0]=m.state->error;control[1]=m.counts[c.world+1];control[2]=m.counts[c.world+2];
        control[3]=*CacheEpoch(d);
        hep::CopyBytes(reinterpret_cast<__gm__ uint64_t*>(d.arena+d.layout.controlMatrix)+c.rank*8,control,64);
    }
    ExchangeMark(d,m.state->phase,1);
    if(mode!=hep::PayloadOnly) {
        WriteSlot(d.xn[hep::CommandMode],mode);
        Signal(d,++epoch);
        if(!Await(d,epoch)) return false;
        ++Metrics(d)->metadataRounds;
        if(mode==hep::FullCounts) {
            ++Metrics(d)->countRounds;
            Metrics(d)->metadataSentBytes+=(c.world-1)*hep::CountPitch(c)*8ULL;
            if(!combine) hep::CopyBytes(CountCache(d,uint32_t(m.state->phase)),m.matrix,
                uint64_t(c.world)*hep::CountPitch(c)*8);
        } else {
            ++Metrics(d)->controlRounds;Metrics(d)->metadataSentBytes+=(c.world-1)*64ULL;
            auto* controls=reinterpret_cast<__gm__ uint64_t*>(d.arena+d.layout.controlMatrix);
            for(uint32_t p=0;p<c.world;++p) {
                auto* row=m.matrix+uint64_t(p)*hep::CountPitch(c);
                row[c.world]=controls[p*8];row[c.world+1]=controls[p*8+1];row[c.world+2]=controls[p*8+2];
                if(controls[p*8+3]!=dispatchEpoch) row[c.world]=hep::BadRecord;
            }
        }
    }
    ExchangeMark(d,m.state->phase,2);
    const bool planning=hep::NeedsMultipath(m.state->phase);
    hep::PlanTiming planTiming{};
    auto* trace=planning&&d.profilePlan?&planTiming:nullptr;
    if(trace) trace->phase=m.state->phase;
    const auto beforeBytes=m.state->relayBytes,beforeFlows=m.state->relayFlows;
    // Reserved per-core UB slice, used only by scalar planner on core 0.
    // Payload engines skip UB [32768,65536) and drain before every phase barrier.
    // No TPipe setup or extra launch per phase.
    constexpr uint32_t plannerUbOffset=32768;
    static_assert(plannerUbOffset+sizeof(hep::FastWork)<=65536,"planner UB reservation");
    AscendC::LocalTensor<uint64_t> plannerUb(AscendC::TPosition::VECCALC,
        plannerUbOffset,sizeof(hep::FastWork)/sizeof(uint64_t));
    auto* plannerWork=reinterpret_cast<__ubuf__ hep::FastWork*>(plannerUb.GetPhyAddr());
    hep::PlanConfigured(c,m,planning&&!d.directOnly,
        reinterpret_cast<__gm__ const hep::FastTopology*>(d.arena+d.layout.fastTopology),
        plannerWork,planning?&Metrics(d)->plan:nullptr,trace);
    ExchangeMark(d,m.state->phase,3);
    if(planning) {
        Metrics(d)->planCalls=d.directOnly?0:1;Metrics(d)->planPhase=m.state->phase;
    }
    Metrics(d)->relayBytes[m.state->phase]=m.state->relayBytes-beforeBytes;
    Metrics(d)->relayFlows[m.state->phase]=m.state->relayFlows-beforeFlows;
    auto* addresses=reinterpret_cast<__gm__ uint64_t*>(d.arena+d.layout.xnMap);
    for(uint32_t p=0;p<c.world;++p) {
        auto choice=hep::Read(m.choices+uint64_t(c.rank)*c.world+p);
        if(m.state->error) choice=hep::Choice{};
        choice=hep::PayloadChoice(choice,d.forceDirectAfterPlan);
        // Debug readback is the actual published command, while metrics retain
        // the planner candidate. Same bookkeeping in A/B/C; no second Plan().
        if(planning) hep::Store(reinterpret_cast<__gm__ hep::Choice*>(d.arena+d.layout.lastChoices)+p,choice);
        const auto base=p*hep::PeerFields;
        WriteSlot(addresses[base+hep::SourceAddress],d.arena+d.layout.send+m.offsets[p]*hep::WireStride(c,m.state->phase));
        WriteSlot(addresses[base+hep::ReceiveAddress],d.arena+d.layout.recv+m.offsets[c.world+p]*hep::WireStride(c,m.state->phase));
        if(p!=c.rank) {
            WriteSlot(addresses[base+hep::DirectBytes],choice.directBytes);
            WriteSlot(addresses[base+hep::RelayBytes],choice.relayBytes);
            WriteSlot(addresses[base+hep::PathIndex],choice.path);
        }
    }
    // Self is a contiguous source-rank segment; CCU copies it after issuing
    // remote writes. No payload byte is copied by the planning AIV.
    const auto selfBytes=m.state->error?0:m.matrix[uint64_t(c.rank)*hep::CountPitch(c)+c.rank]*hep::WireStride(c,m.state->phase);
    const auto self=hep::SelfCopyPlan(selfBytes);
    WriteSlot(d.xn[hep::SelfChunks],self.chunks);
    for(uint32_t i=0;i<4;++i) WriteSlot(d.xn[hep::SelfGo0+i],self.go[i]);
    WriteSlot(d.xn[hep::ErrorStatus],m.state->error);
    // Always signal payload, including the metadata-free cached return.
    // This is its ONLY gate; FullCounts/ControlOnly have one earlier gate too.
    WriteSlot(d.xn[hep::CommandMode],hep::PayloadOnly);
    Signal(d,++epoch);
    ExchangeMark(d,m.state->phase,4);
    if(trace) trace->published=HepPlanClock();
    if(!Await(d,epoch)) return false;
    ExchangeMark(d,m.state->phase,5);
    if(trace) {
        trace->payloadDone=HepPlanClock();
        hep::Store(reinterpret_cast<__gm__ hep::PlanTiming*>(d.arena+d.layout.planTiming),planTiming);
    }
    const auto error=*reinterpret_cast<volatile __gm__ uint64_t*>(d.xn[hep::ErrorStatus]);
    m.state->error=hep::Max(m.state->error,error);
    ++Metrics(d)->payloadRounds;
    ExchangeMark(d,m.state->phase,6);
    return true;
}
#if HEP_VECTOR_PAYLOAD
#define HEP_PAYLOAD(name) hep::Pipeline##name
#else
#define HEP_PAYLOAD(name) hep::name
#endif
__aicore__ inline void StageBegin(hep::Device d,uint32_t op) {
    if(!d.profileStages) return;
    auto* t=reinterpret_cast<__gm__ hep::StageTiming*>(d.arena+d.layout.stageTiming);
    for(uint32_t i=0;i<hep::StageTimingSlots;++i) t->value[op][get_block_idx()][i]=0;
}
__aicore__ inline void StageMark(hep::Device d,uint32_t op,uint32_t slot) {
    if(!d.profileStages) return;
    auto* t=reinterpret_cast<__gm__ hep::StageTiming*>(d.arena+d.layout.stageTiming);
    // Diagnostic only: draining pipes exposes stage boundaries and perturbs
    // overlap. Raw SYS_CNT ticks, never assumed to be ns or core clock cycles.
    t->value[op][get_block_idx()][slot]=HepPlanClock();
}
__aicore__ inline void StageEnd(hep::Device d,uint32_t op) {
    if(!d.profileStages) return;
    auto* t=reinterpret_cast<__gm__ hep::StageTiming*>(d.arena+d.layout.stageTiming);
    t->value[op][get_block_idx()][17]=1;
    Flush(d.arena);
}
__aicore__ inline hep::IndexedPlan GetIndexed(hep::Device d) {
    return hep::IndexedMemory(d.config,d.arena+d.layout.indexed);
}
__aicore__ inline void IndexedDispatch(hep::Device d,hep::Memory m,hep::Work w,hep::DispatchArgs a) {
    auto c=d.config;c.tokens=d.localTokens;auto p=GetIndexed(d);
    auto* ranks=reinterpret_cast<__gm__ int32_t*>(a.ranks);
    auto* experts=reinterpret_cast<__gm__ int32_t*>(a.experts);
    auto* weights=reinterpret_cast<__gm__ float*>(a.weights);
    hep::CountPrimary(c,m,p,ranks,experts,weights,a.scales!=0,get_block_idx(),get_block_num());
    Barrier(d);
    if(!get_block_idx()) {hep::PrefixMeta(c,m,p,get_block_num(),hep::DispatchPrimary);p.sizes[2]=m.state->packed;}
    Barrier(d);
    hep::EmitPrimary(c,m,w,p,ranks,experts,weights,get_block_idx(),get_block_num());
}
__aicore__ inline void IndexedFanout(hep::Device d,hep::Memory m,hep::Work w) {
    auto p=GetIndexed(d);
    hep::CountFanout(d.config,m,p,get_block_idx(),get_block_num());Barrier(d);
    if(!get_block_idx()) {p.sizes[0]=m.state->received;hep::PrefixMeta(d.config,m,p,get_block_num(),hep::DispatchExpand);}
    Barrier(d);hep::EmitFanout(d.config,m,w,p,get_block_idx(),get_block_num());
}
__aicore__ inline void IndexedExperts(hep::Device d,hep::Memory m,hep::Work w,hep::DispatchArgs a) {
    auto p=GetIndexed(d);
    hep::CountExperts(d.config,m,p,a.outputScales!=0,get_block_idx(),get_block_num());Barrier(d);
    if(!get_block_idx()) {
        p.sizes[1]=m.state->received;hep::PrefixMeta(d.config,m,p,get_block_num(),hep::DispatchExpand,true);
        *reinterpret_cast<__gm__ uint64_t*>(a.count)=m.state->error?0:m.state->experts;
    }
    Barrier(d);hep::EmitExperts(d.config,m,w,p,reinterpret_cast<__gm__ int32_t*>(a.ids),get_block_idx(),get_block_num());
}
__aicore__ inline void IndexedReverse(hep::Device d,hep::Memory m,hep::Work w,bool secondary,uint64_t epoch) {
    auto p=GetIndexed(d);
    if(!get_block_idx()) hep::BeginReverse(d.config,m,p,secondary,CountCache(d,secondary?0:1),*CacheEpoch(d),epoch);
    Barrier(d);hep::EmitReverse(d.config,m,w,secondary?p.secondary:p.primary,get_block_idx(),get_block_num());
}
__aicore__ inline void StageSkip(hep::Device d,uint32_t op,uint32_t first,uint32_t last) {
    if(!d.profileStages) return;
    auto* t=reinterpret_cast<__gm__ hep::StageTiming*>(d.arena+d.layout.stageTiming);
    const auto stamp=t->value[op][get_block_idx()][first-1];
    for(uint32_t i=first;i<=last;++i) t->value[op][get_block_idx()][i]=stamp;
}
__aicore__ inline void SingleGroupDispatch(hep::Device d,hep::DispatchArgs a,uint64_t epoch) {
    const auto core=get_block_idx(),cores=get_block_num();
    Flush(d.arena);auto m=GetMemory(d);auto w=GetWork(d);auto p=GetIndexed(d);
    StageBegin(d,0);StageMark(d,0,0);StageSkip(d,0,1,6);
    if(core==0&&m.state->error!=hep::DeviceTimeout) {
        hep::Store(m.state,hep::State{});hep::Store(Metrics(d),hep::Metrics{});
        Metrics(d)->aivBlocks=cores;*CacheEpoch(d)=0;
    }
    auto local=d.config;local.tokens=d.localTokens;
    auto* ranks=reinterpret_cast<__gm__ int32_t*>(a.ranks);
    auto* experts=reinterpret_cast<__gm__ int32_t*>(a.experts);
    auto* weights=reinterpret_cast<__gm__ float*>(a.weights);
    hep::CountPrimary(local,m,p,ranks,experts,weights,a.scales!=0,core,cores,true);
    Barrier(d);
    if(core==0) {hep::PrefixMeta(local,m,p,cores,hep::DispatchExpand);p.sizes[2]=m.state->packed;}
    Barrier(d);hep::EmitPrimary(local,m,w,p,ranks,experts,weights,core,cores,true);
    StageMark(d,0,7);Barrier(d);StageMark(d,0,8);
    if(m.state->error==hep::DeviceTimeout) return;
    // Directly pack each distinct destination from the original input. There
    // is no first-stage self copy or intermediate fanout buffer.
    HEP_PAYLOAD(CopyDispatch)(d.config,m,w,reinterpret_cast<__gm__ uint8_t*>(a.hidden),
        reinterpret_cast<__gm__ uint8_t*>(a.scales),core,cores);
    StageMark(d,0,9);Barrier(d);StageMark(d,0,10);
    if(core==0) hep::EndPack(d.config,m,reinterpret_cast<__gm__ uint64_t*>(a.background));
    StageMark(d,0,11);
    if(core==0) Exchange(d,epoch,0);
    Barrier(d);StageMark(d,0,12);
    if(m.state->error==hep::DeviceTimeout) return;
    IndexedExperts(d,m,w,a);
    if(core==0&&!m.state->error) *CacheEpoch(d)=epoch;
    StageMark(d,0,13);Barrier(d);StageMark(d,0,14);
    HEP_PAYLOAD(CopyExpertPart)(d.config,m,w,reinterpret_cast<__gm__ uint8_t*>(a.output),hep::DispatchBytes(d.config),0,core,cores);
    HEP_PAYLOAD(CopyExpertPart)(d.config,m,w,reinterpret_cast<__gm__ uint8_t*>(a.outputScales),hep::ScaleBytes(d.config),hep::DispatchBytes(d.config),core,cores);
    StageMark(d,0,15);Barrier(d);StageMark(d,0,16);StageEnd(d,0);
}
__aicore__ inline void SingleGroupCombine(hep::Device d,hep::CombineArgs a,uint64_t epoch) {
    const auto core=get_block_idx(),cores=get_block_num();const auto dispatchEpoch=epoch;
    Flush(d.arena);auto m=GetMemory(d);auto w=GetWork(d);
    StageBegin(d,1);StageMark(d,1,0);
    if(core==0) {hep::Store(Metrics(d),hep::Metrics{});Metrics(d)->aivBlocks=cores;}
    IndexedReverse(d,m,w,false,dispatchEpoch);w=hep::ReverseWork(w,GetIndexed(d).primary);
    StageMark(d,1,1);Barrier(d);StageMark(d,1,2);
    if(m.state->error==hep::DeviceTimeout) return;
    HEP_PAYLOAD(ReduceWire)(d.config,m,w,reinterpret_cast<__gm__ uint8_t*>(a.input),a.weighted!=0,false,core,cores);
    StageMark(d,1,3);Barrier(d);StageMark(d,1,4);
    if(core==0) hep::EndPack(d.config,m,reinterpret_cast<__gm__ uint64_t*>(a.background));
    StageMark(d,1,5);
    if(core==0) Exchange(d,epoch,dispatchEpoch);
    Barrier(d);StageMark(d,1,6);StageSkip(d,1,7,12);
    if(m.state->error==hep::DeviceTimeout) return;
    if(core==0) hep::ValidateReverseOutput(m,GetIndexed(d).sizes[2]);
    w=hep::ReverseWork(w,GetIndexed(d).final);
    StageMark(d,1,13);Barrier(d);StageMark(d,1,14);
    auto local=d.config;local.tokens=d.localTokens;
    // This is the same contributor-ordered sum previously performed at the
    // source primary, followed by a redundant BF16 self return and copy.
    HEP_PAYLOAD(ReduceFinal)(local,m,w,reinterpret_cast<__gm__ uint8_t*>(a.output),core,cores);
    StageMark(d,1,15);Barrier(d);StageMark(d,1,16);StageEnd(d,1);
}
[[bisheng::core_ratio(0,1)]] __global__ __aicore__ void DispatchKernel(hep::Device d,hep::DispatchArgs a,uint64_t epoch) {
    if(d.singleGroup) {SingleGroupDispatch(d,a,epoch);return;}
    const auto core=get_block_idx(),cores=get_block_num();
    Flush(d.arena);auto m=GetMemory(d);auto w=GetWork(d);
    StageBegin(d,0);StageMark(d,0,0);
    if(core==0&&m.state->error!=hep::DeviceTimeout) {
        hep::Store(m.state,hep::State{});hep::Store(Metrics(d),hep::Metrics{});
        Metrics(d)->aivBlocks=cores;*CacheEpoch(d)=0;
        auto local=d.config;local.tokens=d.localTokens;
        if(!d.indexedMetadata) hep::PrepareDispatch(local,m,w,reinterpret_cast<__gm__ int32_t*>(a.ranks),
            reinterpret_cast<__gm__ int32_t*>(a.experts),reinterpret_cast<__gm__ float*>(a.weights),a.scales!=0);
    }
    if(d.indexedMetadata) IndexedDispatch(d,m,w,a);
    StageMark(d,0,1);
    Barrier(d);StageMark(d,0,2);if(m.state->error==hep::DeviceTimeout) return;
    HEP_PAYLOAD(CopyDispatch)(d.config,m,w,reinterpret_cast<__gm__ uint8_t*>(a.hidden),
        reinterpret_cast<__gm__ uint8_t*>(a.scales),core,cores);
    StageMark(d,0,3);Barrier(d);StageMark(d,0,4);
    if(core==0) hep::EndPack(d.config,m,reinterpret_cast<__gm__ uint64_t*>(a.background));
    StageMark(d,0,5);
    bool exchanged=false;
    if(core==0) exchanged=Exchange(d,epoch,0);
    if(d.indexedMetadata) Barrier(d);
    StageMark(d,0,6);
    if(d.indexedMetadata) IndexedFanout(d,m,w);
    else if(core==0&&exchanged) hep::PrepareFanout(d.config,m,w);
    StageMark(d,0,7);
    Barrier(d);StageMark(d,0,8);if(m.state->error==hep::DeviceTimeout) return;
    HEP_PAYLOAD(CopyFanout)(d.config,m,w,core,cores);
    StageMark(d,0,9);Barrier(d);StageMark(d,0,10);
    if(core==0) hep::EndPack(d.config,m,reinterpret_cast<__gm__ uint64_t*>(a.background));
    StageMark(d,0,11);
    if(core==0) exchanged=Exchange(d,epoch,0);
    if(d.indexedMetadata) Barrier(d);
    StageMark(d,0,12);
    if(d.indexedMetadata) {
        IndexedExperts(d,m,w,a);
        if(core==0&&!m.state->error) *CacheEpoch(d)=epoch;
    } else if(core==0&&exchanged) {
            hep::PrepareExperts(d.config,m,w,reinterpret_cast<__gm__ int32_t*>(a.ids),
                reinterpret_cast<__gm__ uint64_t*>(a.count),a.outputScales!=0);
            if(!m.state->error) *CacheEpoch(d)=epoch;
    }
    StageMark(d,0,13);
    Barrier(d);StageMark(d,0,14);if(m.state->error==hep::DeviceTimeout) return;
    HEP_PAYLOAD(CopyExpertPart)(d.config,m,w,reinterpret_cast<__gm__ uint8_t*>(a.output),hep::DispatchBytes(d.config),0,core,cores);
    HEP_PAYLOAD(CopyExpertPart)(d.config,m,w,reinterpret_cast<__gm__ uint8_t*>(a.outputScales),hep::ScaleBytes(d.config),hep::DispatchBytes(d.config),core,cores);
    StageMark(d,0,15);Barrier(d);StageMark(d,0,16);StageEnd(d,0);
}
[[bisheng::core_ratio(0,1)]] __global__ __aicore__ void CombineKernel(hep::Device d,hep::CombineArgs a,uint64_t epoch) {
    if(d.singleGroup) {SingleGroupCombine(d,a,epoch);return;}
    const auto core=get_block_idx(),cores=get_block_num();const auto dispatchEpoch=epoch;
    Flush(d.arena);auto m=GetMemory(d);auto w=GetWork(d);
    StageBegin(d,1);StageMark(d,1,0);
    if(core==0) {
        hep::Store(Metrics(d),hep::Metrics{});Metrics(d)->aivBlocks=cores;
        if(!d.indexedMetadata) hep::PrepareReduction(d.config,m,w,false);
    }
    if(d.indexedMetadata) {IndexedReverse(d,m,w,false,dispatchEpoch);w=hep::ReverseWork(w,GetIndexed(d).primary);}
    StageMark(d,1,1);
    Barrier(d);StageMark(d,1,2);if(m.state->error==hep::DeviceTimeout) return;
    HEP_PAYLOAD(ReduceWire)(d.config,m,w,reinterpret_cast<__gm__ uint8_t*>(a.input),a.weighted!=0,false,core,cores);
    StageMark(d,1,3);Barrier(d);StageMark(d,1,4);
    if(core==0) hep::EndPack(d.config,m,reinterpret_cast<__gm__ uint64_t*>(a.background));
    StageMark(d,1,5);
    bool exchanged=false;
    if(core==0) exchanged=Exchange(d,epoch,dispatchEpoch);
    if(d.indexedMetadata) Barrier(d);
    StageMark(d,1,6);
    if(d.indexedMetadata) {IndexedReverse(d,m,w,true,dispatchEpoch);w=hep::ReverseWork(w,GetIndexed(d).secondary);}
    else if(core==0&&exchanged) hep::PrepareReduction(d.config,m,w,true);
    StageMark(d,1,7);
    Barrier(d);StageMark(d,1,8);if(m.state->error==hep::DeviceTimeout) return;
    HEP_PAYLOAD(ReduceWire)(d.config,m,w,nullptr,false,true,core,cores);
    StageMark(d,1,9);Barrier(d);StageMark(d,1,10);
    if(core==0) hep::EndPack(d.config,m,reinterpret_cast<__gm__ uint64_t*>(a.background));
    StageMark(d,1,11);
    if(core==0) exchanged=Exchange(d,epoch,dispatchEpoch);
    if(d.indexedMetadata) Barrier(d);
    StageMark(d,1,12);
    if(d.indexedMetadata) {
        if(core==0) hep::ValidateReverseOutput(m,GetIndexed(d).sizes[2]);
        w=hep::ReverseWork(w,GetIndexed(d).final);
    } else if(core==0&&exchanged) {
        auto local=d.config;local.tokens=d.localTokens;hep::PrepareFinal(local,m,w);
    }
    StageMark(d,1,13);
    Barrier(d);StageMark(d,1,14);if(m.state->error==hep::DeviceTimeout) return;
    auto local=d.config;local.tokens=d.localTokens;
    HEP_PAYLOAD(ReduceFinal)(local,m,w,reinterpret_cast<__gm__ uint8_t*>(a.output),core,cores);
    StageMark(d,1,15);Barrier(d);StageMark(d,1,16);StageEnd(d,1);
}

// One logical communication stage: FullCounts gate, then payload gate.
// Reuse production publication, diagnostics and error rendezvous verbatim.
[[bisheng::core_ratio(0,1)]] __global__ __aicore__ void MatrixPlanKernel(hep::Device d,uint64_t epoch) {
    if(get_block_idx()) return;
    Flush(d.arena);
    auto m=GetMemory(d);
    hep::Store(m.state,hep::State{});
    hep::Store(Metrics(d),hep::Metrics{});
    Metrics(d)->aivBlocks=1;
    m.state->phase=hep::DispatchExpand; // activate planning, no token pack/expand
    for(uint32_t p=0;p<d.config.world;++p) m.state->packed+=m.counts[p];
    Exchange(d,epoch,0);
    Flush(d.arena);
}
extern "C" void hep_matrix_launch(void* stream,hep::Device d,uint64_t epoch) {
    MatrixPlanKernel<<<1,nullptr,stream>>>(d,epoch);
}
// Native-layout transport: counts already gathered by native preprocessing.
// A single payload gate; all address/error/Done handshakes remain unchanged.
[[bisheng::core_ratio(0,1)]] __global__ __aicore__ void TransportKernel(
    hep::Device d,uint64_t epoch,uint64_t sendRows,uint64_t recvRows) {
    if(get_block_idx()) return;
    Flush(d.arena);
    auto m=GetMemory(d);
    hep::Store(m.state,hep::State{});
    hep::Store(Metrics(d),hep::Metrics{});
    Metrics(d)->aivBlocks=1;
    m.state->phase=hep::DispatchExpand;
    hep::LoadTransportMatrix(d.config,m,
        reinterpret_cast<__gm__ const int64_t*>(d.transportMatrix),
        d.transportTranspose,sendRows,recvRows);
    Exchange(d,epoch,0);
    Flush(d.arena);
    // Do not let an asynchronous model forward consume an invalid receive
    // buffer. Peer errors first rendezvous through the normal CCU protocol.
    if(m.state->error) AscendC::Trap();
}
extern "C" void hep_transport_launch(void* stream,hep::Device d,uint64_t epoch,
    uint64_t sendRows,uint64_t recvRows) {
    TransportKernel<<<1,nullptr,stream>>>(d,epoch,sendRows,recvRows);
}
extern "C" void hep_dispatch_fused_launch(void* stream,hep::Device d,hep::DispatchArgs a,uint64_t epoch) {
    DispatchKernel<<<d.dispatchCores,nullptr,stream>>>(d,a,epoch);
}
extern "C" void hep_combine_fused_launch(void* stream,hep::Device d,hep::CombineArgs a,uint64_t epoch) {
    CombineKernel<<<d.combineCores,nullptr,stream>>>(d,a,epoch);
}

// Diagnostic: many handshakes inside ONE AIV invocation, without peer traffic.
// Uses the exact production WriteSlot/Signal/Await functions above.
[[bisheng::core_ratio(0,1)]] __global__ __aicore__ void MailboxProbeKernel(hep::Device d,uint32_t rounds) {
    auto m=GetMemory(d);hep::Store(m.state,hep::State{});
    for(uint64_t epoch=1;epoch<=rounds;++epoch) {
        const uint64_t sent=0x5a3c000000000000ULL+epoch*257;
        WriteSlot(d.xn[hep::SourceAddress],sent);
        WriteSlot(d.xn[hep::DirectBytes],epoch*64);
        WriteSlot(d.xn[hep::RelayBytes],epoch*128);
        WriteSlot(d.xn[hep::PathIndex],epoch%3);
        WriteSlot(d.xn[hep::CommandMode],hep::PayloadOnly);
        Signal(d,epoch);
        if(!Await(d,epoch)) break;
        Flush(d.xn[hep::ReceiveAddress]);
        const auto echo=*reinterpret_cast<volatile __gm__ uint64_t*>(d.xn[hep::ReceiveAddress]);
        if(!m.state->error) {
            m.state->experts=sent;m.state->received=echo;
            if(echo!=sent) m.state->error=hep::BadRecord;
        }
        // Finish the local handshake program even after an echo mismatch so
        // the host can report it without leaving the CCU waiting on a gate.
        m.state->packed=epoch;
    }
    Flush(d.arena);
}
extern "C" void hep_mailbox_probe_launch(void* stream,hep::Device d,uint32_t rounds) {
    MailboxProbeKernel<<<1,nullptr,stream>>>(d,rounds);
}

extern "C" uint32_t hep_payload_implementation() { return HEP_VECTOR_PAYLOAD; }
extern "C" uint32_t hep_device_protocol_version() { return 3; }
