#pragma once
#include "core.h"
namespace hep {
struct Layout {
    uint64_t send, recv, accum, counts, matrix, offsets, index, mapping, state,
        choices, loads, paths, capacities, groups, bytes;
};
struct Device {
    Config config;
    Layout layout;
    uint64_t arena, xn[XnCount], gate;
};
}
extern "C" void hep_pack_launch(void*, hep::Device, uint32_t, uint64_t,
    uint64_t, uint64_t, uint64_t, uint64_t, uint32_t, uint64_t);
extern "C" void hep_plan_launch(void*, hep::Device);
extern "C" void hep_finish_launch(void*, hep::Device, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t);
extern "C" void hep_submit_launch(void*, hep::Device, uint32_t, uint64_t);
extern "C" void hep_wait_launch(void*, hep::Device, uint64_t, uint64_t);

extern "C" void hep_init_launch(void*, hep::Device);
