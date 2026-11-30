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
        reinterpret_cast<__gm__ uint32_t*>(a+l.capacities), reinterpret_cast<__gm__ uint32_t*>(a+l.groups)};
}
__aicore__ inline void Flush(uint64_t address) {
    dcci(reinterpret_cast<__gm__ uint8_t*>(address), cache_line_t::ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
    pipe_barrier(PIPE_ALL);
}
__aicore__ inline void Publish(uint64_t address, uint64_t value) {
    Flush(address);
    *reinterpret_cast<volatile __gm__ uint64_t*>(address) = value;
    Flush(address);
}
__global__ __aicore__ void InitKernel(hep::Device d) {
    if (get_block_idx()) return;
    for (uint32_t i=0; i<hep::XnCount; ++i) Publish(d.xn[i], 0);
}
extern "C" void hep_init_launch(void* stream, hep::Device d) { InitKernel<<<1, nullptr, stream>>>(d); }
__global__ __aicore__ void PackKernel(hep::Device d, uint32_t stage,
    uint64_t input, uint64_t ranks, uint64_t experts, uint64_t weights, uint64_t background, uint32_t weighted, uint64_t scales) {
    if (get_block_idx()) return;
    auto m = GetMemory(d);
    Flush(d.arena);
    if (m.state->error == hep::DeviceTimeout) { hep::EndPack(d.config,m,nullptr); Flush(d.arena); return; }
    if (stage == hep::DispatchPrimary) {
        hep::Store(m.state, hep::State{});
        hep::PackDispatch(d.config, m, reinterpret_cast<__gm__ uint8_t*>(input),
            reinterpret_cast<__gm__ int32_t*>(ranks), reinterpret_cast<__gm__ int32_t*>(experts),
            reinterpret_cast<__gm__ float*>(weights), reinterpret_cast<__gm__ uint8_t*>(scales));
    } else if (stage == hep::DispatchExpand) hep::PackExpand(d.config, m);
    else if (stage == hep::CombinePrimary)
        hep::PackCombine(d.config, m, reinterpret_cast<__gm__ uint8_t*>(input), weighted != 0);
    else hep::PackReturn(d.config, m);
    m.state->phase = stage;
    hep::EndPack(d.config, m, reinterpret_cast<__gm__ const uint64_t*>(background));
    Flush(d.arena);
}
__global__ __aicore__ void PlanKernel(hep::Device d) {
    if (get_block_idx()) return;
    Flush(d.arena);
    hep::Plan(d.config, GetMemory(d));
    Flush(d.arena);
}
__global__ __aicore__ void FinishKernel(hep::Device d, uint32_t combine,
    uint64_t output, uint64_t ids, uint64_t count, uint64_t scales) {
    if (get_block_idx()) return;
    Flush(d.arena);
    if (combine) hep::Finish(d.config, GetMemory(d), reinterpret_cast<__gm__ uint8_t*>(output));
    else hep::Expand(d.config, GetMemory(d), reinterpret_cast<__gm__ uint8_t*>(output),
        reinterpret_cast<__gm__ int32_t*>(ids), reinterpret_cast<__gm__ uint64_t*>(count), reinterpret_cast<__gm__ uint8_t*>(scales));
    Flush(output);
}
__global__ __aicore__ void SubmitKernel(hep::Device d, uint32_t peer, uint64_t epoch) {
    if (get_block_idx()) return;
    auto m = GetMemory(d);
    const auto c = d.config;
    if (m.state->error == hep::DeviceTimeout) return;
    auto choice = hep::Read(m.choices + uint64_t(c.rank) * c.world + peer);
    // On local device failure, still release the peer protocol with zero bytes.
    if (m.state->error) choice = hep::Choice{};
    Publish(d.xn[hep::SourceAddress], d.arena + d.layout.send + m.offsets[peer] * hep::WireStride(c,m.state->phase));
    Publish(d.xn[hep::ReceiveAddress], d.arena + d.layout.recv + m.offsets[c.world + peer] * hep::WireStride(c,m.state->phase));
    Publish(d.xn[hep::DirectBytes], choice.directBytes);
    Publish(d.xn[hep::RelayBytes], choice.relayBytes);
    Publish(d.xn[hep::PathIndex], choice.path);
    Publish(d.xn[hep::Epoch], epoch);
    Publish(d.gate, (1ULL << 63) | 1ULL);
}
__global__ __aicore__ void WaitKernel(hep::Device d, uint64_t epoch, uint64_t maxPolls) {
    if (get_block_idx()) return;
    uint64_t done = 0;
    for (uint64_t i = 0; i < maxPolls; ++i) {
        Flush(d.xn[hep::Done]);
        done = *reinterpret_cast<volatile __gm__ uint64_t*>(d.xn[hep::Done]);
        if (done == epoch) break;
    }
    auto m = GetMemory(d);
    if (done != epoch) m.state->error = hep::DeviceTimeout;
    m.state->sequence = epoch;
    Flush(d.arena);
}
extern "C" void hep_pack_launch(void* stream, hep::Device d, uint32_t stage, uint64_t input,
    uint64_t ranks, uint64_t experts, uint64_t weights, uint64_t background, uint32_t weighted, uint64_t scales) {
    PackKernel<<<1, nullptr, stream>>>(d, stage, input, ranks, experts, weights, background, weighted, scales);
}
extern "C" void hep_plan_launch(void* stream, hep::Device d) { PlanKernel<<<1, nullptr, stream>>>(d); }
extern "C" void hep_finish_launch(void* stream, hep::Device d, uint32_t combine,
    uint64_t output, uint64_t ids, uint64_t count, uint64_t scales) {
    FinishKernel<<<1, nullptr, stream>>>(d, combine, output, ids, count, scales);
}
extern "C" void hep_submit_launch(void* stream, hep::Device d, uint32_t peer, uint64_t epoch) {
    SubmitKernel<<<1, nullptr, stream>>>(d, peer, epoch);
}
extern "C" void hep_wait_launch(void* stream, hep::Device d, uint64_t epoch, uint64_t polls) {
    WaitKernel<<<1, nullptr, stream>>>(d, epoch, polls);
}
