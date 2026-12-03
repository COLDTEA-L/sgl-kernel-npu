#pragma once
#include "core.h"
#include "indexed_plan.h"
#include "execution_schedule.h"
namespace hep {
// Each core owns a 256-byte record, avoiding shared scalar-cache lines.
constexpr uint32_t StageTimingCores = 16, StageTimingSlots = 32;
struct StageTiming { uint64_t value[2][StageTimingCores][StageTimingSlots]; };
struct Layout {
    uint64_t send, recv, accum, counts, matrix, offsets, index, mapping, state,
        choices, loads, paths, capacities, groups, nodes, xnMap, lastChoices, metrics, countCache, cacheEpoch, control, controlMatrix,
        tasks, heads, tails, next, waitTrace, fastTopology, planTiming, stageTiming, indexed, bytes;
};
struct Device {
    Config config;
    Layout layout;
    uint64_t arena, xn[XnCount], gate;
    uint64_t traceXn[2]{}, debugWaitPolls=0;
    uint32_t directOnly = 0;
    uint32_t forceDirectAfterPlan = 0; // matrix diagnostic only
    uint32_t dispatchCores = 1, combineCores = 1, reuseCounts = 1;
    uint32_t profilePlan = 0;
    uint32_t profileStages = 0;
    uint32_t indexedMetadata = 1;
    uint32_t singleGroup = 0;
    uint64_t transportMatrix = 0; // device int64 [world, world], native counts
    uint32_t transportTranspose = 0;
    uint32_t localTokens = 0; // actual local input; config.tokens remains the common index bound
};
struct WaitTrace {
    uint64_t phase, expected, done, command, progress, seenEpoch, polls;
};
struct DispatchArgs {
    uint64_t hidden, ranks, experts, weights, background, output, ids, count, scales, outputScales;
};
struct CombineArgs { uint64_t input, background, output; uint32_t weighted; };
}
extern "C" void hep_dispatch_fused_launch(void*, hep::Device, hep::DispatchArgs, uint64_t);
extern "C" void hep_combine_fused_launch(void*, hep::Device, hep::CombineArgs, uint64_t);
extern "C" void hep_init_launch(void*, hep::Device);
extern "C" void hep_matrix_launch(void*, hep::Device, uint64_t);

extern "C" void hep_mailbox_probe_launch(void*, hep::Device, uint32_t);

// Host-side identity of the loaded device library (no NPU execution).
extern "C" uint32_t hep_payload_implementation();
// Bump when host/device by-value kernel arguments change.
extern "C" uint32_t hep_device_protocol_version();

extern "C" void hep_transport_launch(void*, hep::Device, uint64_t, uint64_t, uint64_t);
