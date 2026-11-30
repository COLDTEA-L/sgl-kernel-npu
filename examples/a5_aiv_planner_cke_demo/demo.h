#pragma once
#include <cstdint>

namespace demo {
constexpr uint32_t kRanks = 8;
constexpr uint32_t kPaths = 9; // 0: direct; h+1: helper h (logical only).
constexpr uint32_t kCapacity = 4096;
enum Xn : uint32_t { Path, DirectBytes, RelayBytes, Epoch, SeenPath, Done, Ready, XnCount };
enum Mode : uint32_t { Gate, Plan, Copy };
struct Input {
    uint32_t load[kRanks * kRanks];
    uint32_t bytes;
    uint32_t source;
    uint32_t destination;
    uint32_t reserved;
};
struct Mailbox {
    uint64_t xn[XnCount];
    uint64_t gate;
};
struct Report {
    uint64_t path, directBytes, relayBytes, epoch;
    uint64_t seenPath, done, ready, timedOut;
};
}
extern "C" void demo_init(void* stream, demo::Mailbox box);
extern "C" void demo_plan(void* stream, void* input, void* report,
                          demo::Mailbox box, uint64_t epoch, uint32_t fire);
extern "C" void demo_fire(void* stream, demo::Mailbox box);
extern "C" void demo_observe(void* stream, void* report, demo::Mailbox box,
                             uint64_t epoch, uint32_t wait, uint64_t maxPolls);
