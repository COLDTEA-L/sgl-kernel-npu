#include <pto/pto-inst.hpp>
#include "demo.h"

// CKE store ordering follows PTO ccu_trigger.hpp (see README provenance).
// XN VA accessibility is an explicit subject of this probe, not assumed PASS.
__aicore__ inline void Publish(uint64_t address, uint64_t value) {
    auto ptr = reinterpret_cast<__gm__ uint64_t*>(address);
    dcci(ptr, cache_line_t::ENTIRE_DATA_CACHE);
    *reinterpret_cast<volatile __gm__ uint64_t*>(address) = value;
    dcci(ptr, cache_line_t::ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
    pipe_barrier(PIPE_ALL);
}
__aicore__ inline uint64_t ReadXn(uint64_t address) {
    auto ptr = reinterpret_cast<__gm__ uint64_t*>(address);
    dcci(ptr, cache_line_t::ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
    return *reinterpret_cast<volatile __gm__ uint64_t*>(address);
}
__aicore__ inline void Fire(demo::Mailbox box) {
    Publish(box.gate, (1ULL << 63) | 1ULL);
}

__global__ __aicore__ void InitKernel(demo::Mailbox box) {
    if (get_block_idx() != 0) return;
    // Run only once, before any CCU task. Never clear a live CKE.
    for (uint32_t i = 0; i < demo::XnCount; ++i) Publish(box.xn[i], 0);
}

__global__ __aicore__ void PlanKernel(__gm__ demo::Input* input,
    __gm__ demo::Report* report, demo::Mailbox box, uint64_t epoch, uint32_t fire) {
    if (get_block_idx() != 0) return;
    // One scalar control program on an AIV; no CPU routing decision.
    const uint32_t src = input->source, dst = input->destination;
    const uint32_t bytes = input->bytes;
    uint64_t directCost = input->load[src * demo::kRanks + dst];
    uint64_t best = directCost;
    uint64_t path = 0;
    for (uint32_t h = 0; h < demo::kRanks; ++h) {
        if (h == src || h == dst) continue;
        uint64_t a = input->load[src * demo::kRanks + h];
        uint64_t b = input->load[h * demo::kRanks + dst];
        uint64_t score = (a > b ? a : b) + 8;
        // Direct wins equal scores; helpers tie by the smaller rank.
        if (score < best) { best = score; path = h + 1; }
    }
    uint64_t directBytes = bytes;
    if (path != 0 && bytes != 0) {
        directBytes = (bytes / (directCost > 2 * best ? 4 : 2) / 64) * 64;
    }
    if (bytes == 0) path = 0;
    const uint64_t relayBytes = bytes - directBytes;
    Publish(box.xn[demo::Path], path);
    Publish(box.xn[demo::DirectBytes], directBytes);
    Publish(box.xn[demo::RelayBytes], relayBytes);
    Publish(box.xn[demo::Epoch], epoch);
    report->path = path;
    report->directBytes = directBytes;
    report->relayBytes = relayBytes;
    report->epoch = epoch;
    // Ordering of the plan stores must precede the CKE write.
    if (fire) Fire(box);
}

__global__ __aicore__ void FireKernel(demo::Mailbox box) {
    if (get_block_idx() == 0) Fire(box);
}

__global__ __aicore__ void ObserveKernel(__gm__ demo::Report* report,
    demo::Mailbox box, uint64_t epoch, uint32_t wait, uint64_t maxPolls) {
    if (get_block_idx() != 0) return;
    uint64_t done = ReadXn(box.xn[demo::Done]);
    uint64_t polls = 0;
    while (wait && done != epoch && polls < maxPolls) {
        done = ReadXn(box.xn[demo::Done]);
        ++polls;
    }
    report->seenPath = ReadXn(box.xn[demo::SeenPath]);
    report->ready = ReadXn(box.xn[demo::Ready]);
    report->done = done;
    report->timedOut = wait && done != epoch;
    dsb(DSB_DDR);
    dcci(reinterpret_cast<__gm__ uint8_t*>(report), cache_line_t::ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
}

extern "C" void demo_init(void* stream, demo::Mailbox box) {
    InitKernel<<<1, nullptr, stream>>>(box);
}
extern "C" void demo_plan(void* stream, void* input, void* report,
                          demo::Mailbox box, uint64_t epoch, uint32_t fire) {
    PlanKernel<<<1, nullptr, stream>>>(reinterpret_cast<__gm__ demo::Input*>(reinterpret_cast<uint64_t>(input)),
        reinterpret_cast<__gm__ demo::Report*>(reinterpret_cast<uint64_t>(report)), box, epoch, fire);
}
extern "C" void demo_fire(void* stream, demo::Mailbox box) {
    FireKernel<<<1, nullptr, stream>>>(box);
}
extern "C" void demo_observe(void* stream, void* report, demo::Mailbox box,
                             uint64_t epoch, uint32_t wait, uint64_t maxPolls) {
    ObserveKernel<<<1, nullptr, stream>>>(reinterpret_cast<__gm__ demo::Report*>(reinterpret_cast<uint64_t>(report)),
                                       box, epoch, wait, maxPolls);
}
