#include <pto/pto-inst.hpp>
#define HEP_FN __aicore__ inline
#define HEP_GM __gm__
#include "device.h"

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
    *reinterpret_cast<volatile __gm__ uint64_t*>(address) = value;
}
__aicore__ inline __gm__ hep::Metrics* Metrics(hep::Device d) {
    return reinterpret_cast<__gm__ hep::Metrics*>(d.arena+d.layout.metrics);
}
__aicore__ inline void Signal(hep::Device d, uint64_t epoch) {
    WriteSlot(d.xn[hep::Epoch], epoch);
    // Publish all command variables and HBM data before releasing the CCU.
    // One flush per command batch, rather than two full-cache flushes per field.
    Flush(d.arena);
    WriteSlot(d.gate, (1ULL<<63)|1ULL);
    Flush(d.gate);
}
__aicore__ inline bool Await(hep::Device d, uint64_t epoch) {
    for (uint64_t i=0; i<100000000; ++i) {
        Flush(d.xn[hep::Done]);
        if (*reinterpret_cast<volatile __gm__ uint64_t*>(d.xn[hep::Done]) == epoch) {
            Flush(d.arena);
            GetMemory(d).state->sequence=epoch;
            return true;
        }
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
    Flush(d.arena);
}
extern "C" void hep_init_launch(void* stream, hep::Device d) { InitKernel<<<1,nullptr,stream>>>(d); }

// Called inside each specialized operator, never launched as a separate kernel.
// Metadata is a small CCU all-peer exchange into fixed, registered HBM slots.
__aicore__ inline bool Exchange(hep::Device d, uint64_t& epoch) {
    auto m=GetMemory(d); const auto c=d.config;
    hep::CopyBytes(m.matrix+uint64_t(c.rank)*hep::CountPitch(c),m.counts,hep::CountPitch(c)*8ULL);
    Signal(d,++epoch);
    if (!Await(d,epoch)) return false;
    ++Metrics(d)->metadataRounds;
    const bool planning=hep::NeedsMultipath(m.state->phase);
    const auto beforeBytes=m.state->relayBytes, beforeFlows=m.state->relayFlows;
    hep::Plan(c,m,planning && !d.directOnly);
    if (planning) {
        Metrics(d)->planCalls=d.directOnly?0:1;
        Metrics(d)->planPhase=m.state->phase;
        // Preserve Combine's stage-1 choices across its direct-only return.
        hep::CopyBytes(reinterpret_cast<__gm__ uint8_t*>(d.arena+d.layout.lastChoices),
            m.choices+uint64_t(c.rank)*c.world,c.world*sizeof(hep::Choice));
    }
    Metrics(d)->relayBytes[m.state->phase]=m.state->relayBytes-beforeBytes;
    Metrics(d)->relayFlows[m.state->phase]=m.state->relayFlows-beforeFlows;
    auto* addresses=reinterpret_cast<__gm__ uint64_t*>(d.arena+d.layout.xnMap);
    for (uint32_t p=0;p<c.world;++p) if(p!=c.rank) {
        auto choice=hep::Read(m.choices+uint64_t(c.rank)*c.world+p);
        if(m.state->error) choice=hep::Choice{};
        const auto base=p*hep::PeerFields;
        WriteSlot(addresses[base+hep::SourceAddress],d.arena+d.layout.send+m.offsets[p]*hep::WireStride(c,m.state->phase));
        WriteSlot(addresses[base+hep::ReceiveAddress],d.arena+d.layout.recv+m.offsets[c.world+p]*hep::WireStride(c,m.state->phase));
        WriteSlot(addresses[base+hep::DirectBytes],choice.directBytes);
        WriteSlot(addresses[base+hep::RelayBytes],choice.relayBytes);
        WriteSlot(addresses[base+hep::PathIndex],choice.path);
    }
    Signal(d,++epoch);
    if (!Await(d,epoch)) return false;
    ++Metrics(d)->payloadRounds;
    return true;
}
__global__ __aicore__ void DispatchKernel(hep::Device d, hep::DispatchArgs a, uint64_t epoch) {
    if(get_block_idx()) return;
    Flush(d.arena);
    auto m=GetMemory(d);
    if(m.state->error==hep::DeviceTimeout) return;
    hep::Store(m.state,hep::State{});
    hep::Store(Metrics(d),hep::Metrics{});
    hep::PackDispatch(d.config,m,reinterpret_cast<__gm__ uint8_t*>(a.hidden),
        reinterpret_cast<__gm__ int32_t*>(a.ranks),reinterpret_cast<__gm__ int32_t*>(a.experts),
        reinterpret_cast<__gm__ float*>(a.weights),reinterpret_cast<__gm__ uint8_t*>(a.scales));
    hep::EndPack(d.config,m,reinterpret_cast<__gm__ uint64_t*>(a.background));
    if(!Exchange(d,epoch)) return; // first copies: direct, no helper search
    hep::PackExpand(d.config,m);
    hep::EndPack(d.config,m,reinterpret_cast<__gm__ uint64_t*>(a.background));
    if(!Exchange(d,epoch)) return; // intra-group fanout: the only Dispatch plan
    hep::Expand(d.config,m,reinterpret_cast<__gm__ uint8_t*>(a.output),
        reinterpret_cast<__gm__ int32_t*>(a.ids),reinterpret_cast<__gm__ uint64_t*>(a.count),
        reinterpret_cast<__gm__ uint8_t*>(a.outputScales));
    Flush(d.arena);
}
__global__ __aicore__ void CombineKernel(hep::Device d, hep::CombineArgs a, uint64_t epoch) {
    if(get_block_idx()) return;
    Flush(d.arena);
    auto m=GetMemory(d);
    if(m.state->error==hep::DeviceTimeout) return;
    hep::Store(Metrics(d),hep::Metrics{});
    hep::PackCombine(d.config,m,reinterpret_cast<__gm__ uint8_t*>(a.input),a.weighted!=0);
    hep::EndPack(d.config,m,reinterpret_cast<__gm__ uint64_t*>(a.background));
    if(!Exchange(d,epoch)) return; // intra-group gather: the only Combine plan
    hep::PackReturn(d.config,m);
    hep::EndPack(d.config,m,reinterpret_cast<__gm__ uint64_t*>(a.background));
    if(!Exchange(d,epoch)) return; // aggregated return: direct, no helper search
    hep::Finish(d.config,m,reinterpret_cast<__gm__ uint8_t*>(a.output));
    Flush(d.arena);
}
extern "C" void hep_dispatch_fused_launch(void* stream, hep::Device d, hep::DispatchArgs a, uint64_t epoch) {
    DispatchKernel<<<1,nullptr,stream>>>(d,a,epoch);
}
extern "C" void hep_combine_fused_launch(void* stream, hep::Device d, hep::CombineArgs a, uint64_t epoch) {
    CombineKernel<<<1,nullptr,stream>>>(d,a,epoch);
}
