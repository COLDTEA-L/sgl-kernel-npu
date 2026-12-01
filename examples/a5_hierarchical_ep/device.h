#pragma once
#include "core.h"
namespace hep {
struct Layout {
    uint64_t send, recv, accum, counts, matrix, offsets, index, mapping, state,
        choices, loads, paths, capacities, groups, nodes, xnMap, lastChoices, metrics, bytes;
};
struct Device {
    Config config;
    Layout layout;
    uint64_t arena, xn[XnCount], gate;
    uint32_t directOnly = 0;
};
struct DispatchArgs {
    uint64_t hidden, ranks, experts, weights, background, output, ids, count, scales, outputScales;
};
struct CombineArgs { uint64_t input, background, output; uint32_t weighted; };
}
extern "C" void hep_dispatch_fused_launch(void*, hep::Device, hep::DispatchArgs, uint64_t);
extern "C" void hep_combine_fused_launch(void*, hep::Device, hep::CombineArgs, uint64_t);
extern "C" void hep_init_launch(void*, hep::Device);
