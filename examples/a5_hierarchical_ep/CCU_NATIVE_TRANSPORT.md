# Native-layout CCU transport for vLLM Ascend

Companion vLLM Ascend fork: [COLDTEA-L/vllm-ascend-v41-private](https://github.com/COLDTEA-L/vllm-ascend-v41-private),
branch `feature/dsv41-prefill-ccu-integration`, based on `f171c530`.
Follow its **docs/features/ccu_prefill_moe.md Steps 1–5** for compilation, raw
transport checks, full real-route correctness, matched performance and EP32/model
validation. This kernel branch is `feature/dsv41-ccu-transport`.

## Interface

`hep_create_v2` and `hep_configure` allocate a persistent registered arena and
normal hierarchical profiles. `hep_transport_configure` is a collective setup
operation on a fresh handle: it adds one metadata-free static CCU profile and
checks shared XN/CKE mappings. That handle is thereafter raw-transport-only.

`hep_transport(handle, stream, input, output, matrix, sendRows, recvRows,
rowBytes, transpose, directOnly)` accepts:

- caller-stream device buffers in source/destination-rank segment order;
- a **device** contiguous int64 `[EP, EP]` matrix already gathered by native
  expert statistics (`matrix[src, dst]` counts records);
- local input and output row counts and a 32-byte-aligned row width, including
  MXFP8's separate 160-byte scale row at hidden width 5120;
- `transpose=1` for Combine using this Dispatch's original matrix;
- direct/multipath policy per complete invocation, never a cached previous plan.

Execution is local asynchronous D2D staging into the registered arena → CCU
launch → AIV count validation/planning/XN publication → CCU address/error
rendezvous and direct+alternate+self payload → AIV Done → local D2D output.
The payload profile has one gate and no count/control exchange. Native HCCL
count AllGather remains outside this API and inside full Dispatch timing.
Self-copy overlaps issued remote writes. Relay remains CCU IO-die forwarding.
Negative counts, capacity/shape errors and peer errors do not release usable
output: errors rendezvous through the existing address/error handshake and the
AIV traps. A failed communicator is not reusable.

No input/output data is copied through the CPU. Local staging is **not** hidden
from timings, and this interface is not zero-copy. Callers must ensure producer
submission ordering before invoking an external C API. The vLLM integration
requires `TASK_QUEUE_ENABLE=0` before Python starts, or its explicitly slower
producer-sync diagnostic setting. It records buffer stream usage and binds each
runtime to one caller stream.

Host/device protocol is version 3; transport ABI is 1. Rebuild both shared
libraries. CANN 9.3.0 is an allowed target; the development server has no NPU.
Compilation/CPU tests do not prove CCU registration or device execution.

## Reusing the full real-route benchmark

`benchmark_moe_replay.py --integrated-ccu --nodes ...` selects the model-facing
CCU dispatcher. Without this flag, the prior custom-data-processing benchmark
is unchanged. Source hashes and the flag enter the report signature; reports
from different paths cannot be resumed together. Use the companion document's
Step 3 commands, including `TASK_QUEUE_ENABLE=0` for native/direct/multipath.

For one physical node, `schedule.integration=native_layout`; the actual native
permutation/quantization/reduction methods execute unchanged. BF16 pairs consume
two epochs, MXFP8 pairs three (scale + data + Combine). For multiple nodes,
`integration=hierarchical`, and the existing CCU dedup/fanout/reduction protocol
is used; native primitives reorder received expert rows. Do not substitute flat
AllToAll for the multi-node route. Original source routes, zero-token ranks,
weighted Combine bounds and the ABC-CBA ordering remain enforced.

CPU coverage includes matrix transpose, ragged/zero rows, offset invariants and
invalid counts at EP2/8/16/32/64/128, alongside the existing hierarchical/vector
oracles. On-NPU raw tests in the companion repository verify exact bytes and
stream ordering before any performance experiment. Full replay checks exact
expert multiset and scale bytes plus token-dependent weighted BF16 output.
