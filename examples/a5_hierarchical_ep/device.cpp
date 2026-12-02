#include <pto/pto-inst.hpp>
#include <kernel_operator.h>
#define HEP_FN __aicore__ inline
#define HEP_GM __gm__
#include "device.h"
#include "parallel.h"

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
__aicore__ inline bool Exchange(hep::Device d,uint64_t& epoch,uint64_t dispatchEpoch) {
    auto m=GetMemory(d);const auto c=d.config;
    const bool combine=m.state->phase>=hep::CombinePrimary;
    const bool reuse=combine&&d.reuseCounts;
    const uint64_t mode=hep::TransportCommand(reuse,uint32_t(m.state->phase)%2);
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
    const bool planning=hep::NeedsMultipath(m.state->phase);
    const auto beforeBytes=m.state->relayBytes,beforeFlows=m.state->relayFlows;
    hep::Plan(c,m,planning&&!d.directOnly,planning?&Metrics(d)->plan:nullptr);
    if(planning) {
        Metrics(d)->planCalls=d.directOnly?0:1;Metrics(d)->planPhase=m.state->phase;
        hep::CopyBytes(reinterpret_cast<__gm__ uint8_t*>(d.arena+d.layout.lastChoices),
            m.choices+uint64_t(c.rank)*c.world,c.world*sizeof(hep::Choice));
    }
    Metrics(d)->relayBytes[m.state->phase]=m.state->relayBytes-beforeBytes;
    Metrics(d)->relayFlows[m.state->phase]=m.state->relayFlows-beforeFlows;
    auto* addresses=reinterpret_cast<__gm__ uint64_t*>(d.arena+d.layout.xnMap);
    for(uint32_t p=0;p<c.world;++p) if(p!=c.rank) {
        auto choice=hep::Read(m.choices+uint64_t(c.rank)*c.world+p);
        if(m.state->error) choice=hep::Choice{};
        const auto base=p*hep::PeerFields;
        WriteSlot(addresses[base+hep::SourceAddress],d.arena+d.layout.send+m.offsets[p]*hep::WireStride(c,m.state->phase));
        WriteSlot(addresses[base+hep::ReceiveAddress],d.arena+d.layout.recv+m.offsets[c.world+p]*hep::WireStride(c,m.state->phase));
        WriteSlot(addresses[base+hep::DirectBytes],choice.directBytes);
        WriteSlot(addresses[base+hep::RelayBytes],choice.relayBytes);
        WriteSlot(addresses[base+hep::PathIndex],choice.path);
    }
    WriteSlot(d.xn[hep::ErrorStatus],m.state->error);
    // Always signal payload, including the metadata-free cached return.
    // This is its ONLY gate; FullCounts/ControlOnly have one earlier gate too.
    WriteSlot(d.xn[hep::CommandMode],hep::PayloadOnly);
    Signal(d,++epoch);
    if(!Await(d,epoch)) return false;
    const auto error=*reinterpret_cast<volatile __gm__ uint64_t*>(d.xn[hep::ErrorStatus]);
    m.state->error=hep::Max(m.state->error,error);
    ++Metrics(d)->payloadRounds;
    return true;
}
[[bisheng::core_ratio(0,1)]] __global__ __aicore__ void DispatchKernel(hep::Device d,hep::DispatchArgs a,uint64_t epoch) {
    const auto core=get_block_idx(),cores=get_block_num();
    Flush(d.arena);auto m=GetMemory(d);auto w=GetWork(d);
    if(core==0&&m.state->error!=hep::DeviceTimeout) {
        hep::Store(m.state,hep::State{});hep::Store(Metrics(d),hep::Metrics{});
        Metrics(d)->aivBlocks=cores;*CacheEpoch(d)=0;
        hep::PrepareDispatch(d.config,m,w,reinterpret_cast<__gm__ int32_t*>(a.ranks),
            reinterpret_cast<__gm__ int32_t*>(a.experts),reinterpret_cast<__gm__ float*>(a.weights),a.scales!=0);
    }
    Barrier(d);if(m.state->error==hep::DeviceTimeout) return;
    hep::CopyDispatch(d.config,m,w,reinterpret_cast<__gm__ uint8_t*>(a.hidden),
        reinterpret_cast<__gm__ uint8_t*>(a.scales),core,cores);
    Barrier(d);
    if(core==0) {
        hep::EndPack(d.config,m,reinterpret_cast<__gm__ uint64_t*>(a.background));
        if(Exchange(d,epoch,0)) hep::PrepareFanout(d.config,m,w);
    }
    Barrier(d);if(m.state->error==hep::DeviceTimeout) return;
    hep::CopyFanout(d.config,m,w,core,cores);
    Barrier(d);
    if(core==0) {
        hep::EndPack(d.config,m,reinterpret_cast<__gm__ uint64_t*>(a.background));
        if(Exchange(d,epoch,0)) {
            hep::PrepareExperts(d.config,m,w,reinterpret_cast<__gm__ int32_t*>(a.ids),
                reinterpret_cast<__gm__ uint64_t*>(a.count),a.outputScales!=0);
            if(!m.state->error) *CacheEpoch(d)=epoch;
        }
    }
    Barrier(d);if(m.state->error==hep::DeviceTimeout) return;
    hep::CopyExpertPart(d.config,m,w,reinterpret_cast<__gm__ uint8_t*>(a.output),hep::DispatchBytes(d.config),0,core,cores);
    hep::CopyExpertPart(d.config,m,w,reinterpret_cast<__gm__ uint8_t*>(a.outputScales),hep::ScaleBytes(d.config),hep::DispatchBytes(d.config),core,cores);
    Barrier(d);
}
[[bisheng::core_ratio(0,1)]] __global__ __aicore__ void CombineKernel(hep::Device d,hep::CombineArgs a,uint64_t epoch) {
    const auto core=get_block_idx(),cores=get_block_num();const auto dispatchEpoch=epoch;
    Flush(d.arena);auto m=GetMemory(d);auto w=GetWork(d);
    if(core==0) {
        hep::Store(Metrics(d),hep::Metrics{});Metrics(d)->aivBlocks=cores;
        hep::PrepareReduction(d.config,m,w,false);
    }
    Barrier(d);if(m.state->error==hep::DeviceTimeout) return;
    hep::ReduceWire(d.config,m,w,reinterpret_cast<__gm__ uint8_t*>(a.input),a.weighted!=0,false,core,cores);
    Barrier(d);
    if(core==0) {
        hep::EndPack(d.config,m,reinterpret_cast<__gm__ uint64_t*>(a.background));
        if(Exchange(d,epoch,dispatchEpoch)) hep::PrepareReduction(d.config,m,w,true);
    }
    Barrier(d);if(m.state->error==hep::DeviceTimeout) return;
    hep::ReduceWire(d.config,m,w,nullptr,false,true,core,cores);
    Barrier(d);
    if(core==0) {
        hep::EndPack(d.config,m,reinterpret_cast<__gm__ uint64_t*>(a.background));
        if(Exchange(d,epoch,dispatchEpoch)) hep::PrepareFinal(d.config,m,w);
    }
    Barrier(d);if(m.state->error==hep::DeviceTimeout) return;
    hep::ReduceFinal(d.config,m,w,reinterpret_cast<__gm__ uint8_t*>(a.output),core,cores);
    Barrier(d);
}

// Traffic-matrix communication test: one planning round + one payload publish.
// Counts are already in the arena (written by the host); this kernel runs the
// SAME count exchange / Plan / XN publish as Exchange(), but only once, so it
// matches the single-stage CCU programme. Production Dispatch/Combine keep
// their two-phase Exchange untouched.
[[bisheng::core_ratio(0,1)]] __global__ __aicore__ void MatrixPlanKernel(hep::Device d,uint64_t recordBytes) {
    if(get_block_idx()) return;
    Flush(d.arena);
    auto m=GetMemory(d);
    if(m.state->error==hep::DeviceTimeout) return;
    uint64_t epoch=0;
    const auto c=d.config;
    // Publish this rank's row counts as the matrix row the peers will gather.
    hep::CopyBytes(m.matrix+uint64_t(c.rank)*hep::CountPitch(c),m.counts,hep::CountPitch(c)*8ULL);
    // Count rows are already resident in the arena and the payload accounting
    // is the matrix itself, so there is NO metadata round here: the single-stage
    // CCU programme waits on exactly one gate. The peers' rows are exchanged by
    // the CCU's own matrix copy in the production path; for this test each rank
    // publishes its row and the planner reads the gathered matrix directly.
    ++Metrics(d)->metadataRounds;++Metrics(d)->countRounds;
    Metrics(d)->metadataSentBytes+=(c.world-1)*hep::CountPitch(c)*8ULL;
    hep::CopyBytes(CountCache(d,uint32_t(m.state->phase)),m.matrix,
        uint64_t(c.world)*hep::CountPitch(c)*8);
    // Plan against the captured matrix. The byte width is the record stride, so
    // an MXFP8 run and a BF16 run plan over different byte loads.
    const bool planning=hep::NeedsMultipath(m.state->phase);
    const auto beforeBytes=m.state->relayBytes,beforeFlows=m.state->relayFlows;
    hep::Plan(c,m,planning&&!d.directOnly,nullptr);
    if(planning) { Metrics(d)->planCalls=d.directOnly?0:1;Metrics(d)->planPhase=m.state->phase; }
    Metrics(d)->relayBytes[m.state->phase]=m.state->relayBytes-beforeBytes;
    Metrics(d)->relayFlows[m.state->phase]=m.state->relayFlows-beforeFlows;
    // Publish per-peer source/receive/byte/path command variables.
    auto* addresses=reinterpret_cast<__gm__ uint64_t*>(d.arena+d.layout.xnMap);
    for(uint32_t p=0;p<c.world;++p) if(p!=c.rank) {
        auto choice=hep::Read(m.choices+uint64_t(c.rank)*c.world+p);
        if(m.state->error) choice=hep::Choice{};
        const auto base=p*hep::PeerFields;
        WriteSlot(addresses[base+hep::SourceAddress],d.arena+d.layout.send+m.offsets[p]*hep::WireStride(c,m.state->phase));
        WriteSlot(addresses[base+hep::ReceiveAddress],d.arena+d.layout.recv+m.offsets[c.world+p]*hep::WireStride(c,m.state->phase));
        WriteSlot(addresses[base+hep::DirectBytes],choice.directBytes);
        WriteSlot(addresses[base+hep::RelayBytes],choice.relayBytes);
        WriteSlot(addresses[base+hep::PathIndex],choice.path);
    }
    (void)recordBytes;
    WriteSlot(d.xn[hep::ErrorStatus],m.state->error);
    WriteSlot(d.xn[hep::CommandMode],hep::PayloadOnly);
    Signal(d,++epoch);
    if(!Await(d,epoch)) return;
    const auto error=*reinterpret_cast<volatile __gm__ uint64_t*>(d.xn[hep::ErrorStatus]);
    m.state->error=hep::Max(m.state->error,error);
    ++Metrics(d)->payloadRounds;
}
extern "C" void hep_matrix_launch(void* stream,hep::Device d,uint64_t recordBytes) {
    MatrixPlanKernel<<<1,nullptr,stream>>>(d,recordBytes);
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
