#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Native-layout byte transport. Configure collectively once on a fresh handle.
// Matrix is DEVICE int64 [world,world] in records, identical on all ranks.
// transpose=1 uses the Dispatch matrix in reverse for Combine. Row stride is
// a 32-byte multiple (e.g. MX scale 160 bytes); payload is never re-quantized.
// Calls enqueue on one caller stream. Producer submission order is the caller's
// responsibility. Buffers/matrix must live until stream completion. Local D2D
// staging into the registered CCU arena is INCLUDED in this operation.
int hep_transport_abi(void);
int hep_transport_configure(void* handle);
int hep_transport(void* handle, void* stream, const void* input, void* output,
    const void* matrix, uint64_t send_rows, uint64_t recv_rows, uint64_t row_bytes,
    uint32_t transpose, uint32_t direct_only);
uint32_t hep_root_bytes(void);
int hep_get_root(void* root);
const char* hep_last_error(void);
// groups/nodes/dies have world entries. A null manifest enables graph paths only.
// dies[r] is rank r's LOCAL IO die. Different ranks may use different die IDs.
// One runtime uses one local die for all its channels, XN, CKE and CCU kernels.
// capacity is the maximum packed or expert row count on EACH rank.
int hep_create(uint32_t rank, uint32_t world, uint32_t tokens, uint32_t width,
    uint32_t topk, uint32_t capacity, const uint32_t* groups, const uint32_t* nodes,
    const uint32_t* dies, uint32_t max_paths, uint32_t enable_l1,
    const char* manifest, const void* data_root, const void* metadata_root, void** handle);
// Dtypes: 0=FP32, 1=BF16, 2=FP8 E4M3FN+MX E8M0 (dispatch only).
// MX scales are raw bytes [T, ceil(H/64), 2], returned in expert-row order.
int hep_create_v2(uint32_t rank, uint32_t world, uint32_t tokens, uint32_t width,
    uint32_t topk, uint32_t capacity, const uint32_t* groups, const uint32_t* nodes,
    const uint32_t* dies, uint32_t max_paths, uint32_t enable_l1,
    const char* manifest, const void* data_root, const void* metadata_root,
    uint32_t dispatch_dtype, uint32_t combine_dtype, void** handle);
int hep_dispatch_v2(void* handle, void* stream, const void* hidden, const void* ranks,
    const void* experts, const void* weights, const void* l1_background,
    void* expert_input, void* expert_ids, void* expert_count,
    const void* mx_scales, void* expert_mx_scales);
int hep_record_bytes(void* handle, uint64_t* dispatch_combine_accumulator);
int hep_dispatch(void* handle, void* stream, const void* hidden, const void* ranks,
    const void* experts, const void* weights, const void* l1_background,
    void* expert_input, void* expert_ids, void* expert_count);
int hep_combine(void* handle, void* stream, const void* expert_output,
    const void* l1_background, uint32_t already_weighted, void* output);
int hep_synchronize(void* handle, uint64_t* status_eight_words);
// Diagnostic only, after completion: world rows of peer/direct/alternate/path/kind/helper.
int hep_debug_plan(void* handle, uint64_t* six_words_per_peer);
// Matrix test: dedicated handle, exact raw record width (64-byte aligned).
// prepare: HOST uint32 rowCounts[world], DEVICE payload, optional HOST TX/RX
// background bytes. Run outside timing; supports zero rows and re-preparation.
int hep_matrix_prepare(void* handle, void* stream, const uint32_t* rowCounts,
    uint64_t recordBytes, const void* devicePayload, uint64_t payloadBytes,
    const uint64_t* background);
// Async run: 1 AIV + 1 CCU, one FullCounts exchange + one payload, sequence +2.
int hep_matrix_run(void* handle, void* stream, uint32_t directOnly);
// Additive diagnostic API: 0=multipath, 1=direct, 2=plan_only (plan then
// publish all-direct). mode2 metrics describe the candidate; debug_plan gives
// the actual published commands. All modes retain identical gates/XN fields.
int hep_matrix_run_mode(void* handle, void* stream, uint32_t mode);
// After synchronize, copy exactly received_records * recordBytes to HOST output.
int hep_matrix_read(void* handle, void* hostOutput, uint64_t outputBytes);
// Set before first Dispatch. Same execution engine, force all payloads direct.
int hep_set_direct_only(void* handle, uint32_t value);
// Diagnostic after completion: plan_calls, metadata_rounds, payload_rounds,
// plan_phase, relay_bytes[4], relay_flows[4]. Phases are 0..3 in execution order.
int hep_execution_metrics(void* handle, uint64_t* twelve_words);
// Local, before first Dispatch: 0 <= actual_tokens <= create.tokens.
// All ranks retain the SAME create.tokens index/layout bound. No padding is sent.
int hep_set_local_tokens(void* handle, uint32_t actual_tokens);
// Synchronous pair-boundary update for persistent model/replay contexts.
// All ranks call in the same order. Keeps registration, arena and sequence;
// rejects unmatched Dispatch, failed runtime and token counts above the bound.
int hep_prepare_iteration(void* handle, uint32_t actual_tokens, uint32_t direct_only);
// Collective, before first Dispatch. Every rank supplies the same options.
// Supported AIV tiers: 1,2,4,8,16. Default: 1/1 and reuse_counts=1.
int hep_configure(void* handle, uint32_t dispatch_aiv, uint32_t combine_aiv, uint32_t reuse_counts);
// HOST output: single_group, dispatch_stages, combine_stages, dispatch_epochs,
// combine_epochs. Query after configure; independent of runtime routing policy.
int hep_execution_schedule(void* handle, uint64_t* five_words);
// First 12 words as above, then count_rounds, control_rounds, cached_phases,
// metadata_sent_bytes (excluding self/control notifications), aiv_blocks.
int hep_execution_metrics_v2(void* handle, uint64_t* seventeen_words);
// First 17 words unchanged, then NODE-wide resource-model peak before/after,
// accepted flag, node-wide alternate flow count, fixed-half candidate peak,
// selected policy (0=direct, 1=fixed half, 2=dynamic target). Scores are
// normalized service units, NOT measured microseconds. Same within each node.
int hep_execution_metrics_v3(void* handle, uint64_t* twenty_three_words);
// Opt-in after completion: nine raw SYS_CNT words, NOT microseconds.
// begin/prepared/loaded/solved/endPlan/published/payloadDone/engine/phase.
// engine: 0 direct/error, 1 reference, 2 compact64, 3 register32.
int hep_plan_timing(void* handle, uint64_t* nine_words);
// Diagnostic only: 1..64 local XN/CKE/echo handshakes in one AIV+CCU launch.
// Requires HEP_DEBUG_WAIT_POLLS and a fresh handle; afterwards only close it
// on success, or terminate processes on failure. Status uses the State layout:
// error, echo, sent, completed, phase, relayBytes, relayFlows, sequence.
int hep_mailbox_probe(void* handle, void* stream, uint32_t rounds, uint64_t* status_eight_words);
int hep_close(void* handle);
#ifdef __cplusplus
}
#endif
