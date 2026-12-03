# AIV payload pipeline validation

Branch: `feature/aiv-payload-pipeline`; base: `67037b1`.

This implements the local MTE/vector pipeline used by the server MoonEP NPU
snapshot: double-buffered copies, source-tile fanout reuse, contributor prefetch,
FP32 vector accumulation and asynchronous BF16/FP32 output stores. It does not
copy MoonEP's SHMEM/UDMA transport. CCU direct/helper/L1 IO-die forwarding,
CCU self-copy overlap, planner selection, endpoint catalog and XN/CKE protocol
are retained. Dispatch and Combine still each launch one AIV kernel and one
CCU kernel. No CPU planning is added.

Current boundary: stage-wide payload publication/barriers remain. This is NOT
page-level CCU transmission overlapped with pack/reduce, nor overlap with expert
GEMM. Metadata preparation is still serial on core 0. Raw matrix benchmarks
bypass the changed data-processing path and cannot measure its speedup.

## 1. Build on the available CANN (target: 9.3.0, no 9.2 version gate)

Preserve uncommitted work. With a clean checkout, fetch the explicit branch ref
(the short fetch form can leave `origin/...` stale):

```bash
git fetch origin +refs/heads/feature/aiv-payload-pipeline:refs/remotes/origin/feature/aiv-payload-pipeline
git switch feature/aiv-payload-pipeline
git merge --ff-only origin/feature/aiv-payload-pipeline
git rev-parse HEAD
```

Run in `examples/a5_hierarchical_ep` after sourcing the container's CANN setup.
Do not change installations or headers to satisfy a version number.

```bash
set -euo pipefail
mkdir -p logs/payload
BUILD_DIR="$PWD/build_vector" HEP_PAYLOAD_IMPL=vector bash build.sh 2>&1 | tee logs/payload/build_vector.log
BUILD_DIR="$PWD/build_scalar" HEP_PAYLOAD_IMPL=scalar bash build.sh 2>&1 | tee logs/payload/build_scalar.log
```

Require `PAYLOAD_PIPELINE_CPU_PASS`, `CPU_SUITE PASS`,
`CCU_GRAPH_ABI_PASS`, `PAYLOAD_BUILD_ABI_PASS`, `ABI_CHECK PASS`, `BUILD PASS` in both logs.
The CPU pipeline oracle covers BF16/MXFP8 dispatch, weighted and preweighted
BF16 combine, widths 1/7/31/33/65/129/1023/1024/1025/5120/8193,
1/2/4/8/16 workers and logical EP8/16/32/64/128. These are CPU correctness
checks, NOT device-event or multi-machine execution evidence.

The two builds use the same metadata preparation, transport and planner; only
bulk payload copy/reduction differs. Use separate processes for the two shared
libraries (never load both device libraries into one Python process). The build
and create checks reject a scalar/vector host/device library mismatch, including
when an old `LD_LIBRARY_PATH` overrides the intended device library.

## 2. Two-card correctness first

Keep the established `HCCL_OP_EXPANSION_MODE=CCU_SCHED`, NIC/IP and visible-card
settings. Use idle cards. For physical cards 0/1 on this machine use `--dies 0,0`.

```bash
for cores in 1 4; do
  for width in 65 1025 5120; do
    torchrun --standalone --nproc_per_node=2 test_distributed.py \
      --library "$PWD/build_vector/libhierarchical_ep.so" \
      --group-size 2 --dies 0,0 --tokens 8 --width "$width" \
      --dispatch-dtype bf16 --combine-dtype bf16 --direct-only \
      --dispatch-aiv "$cores" --combine-aiv "$cores" \
      --signed-inputs --iterations 6
  done
  torchrun --standalone --nproc_per_node=2 test_distributed.py \
    --library "$PWD/build_vector/libhierarchical_ep.so" \
    --group-size 2 --dies 0,0 --tokens 8 --width 5120 \
    --dispatch-dtype mxfp8 --combine-dtype bf16 --prequantized \
    --dispatch-aiv "$cores" --combine-aiv "$cores" \
    --signed-inputs --direct-only --iterations 6
 done
```

Require `HEP_PAYLOAD_PROFILE ... impl=vector double_buffer=1`, all iteration
numerical/byte/scale checks and `HEP_DISTRIBUTED_PASS`. For 6 rounds with count
reuse the last sequence is 42. Width 65 deliberately tests unaligned rows and
partial tiles. No padded GM writes or new per-contributor rounding is allowed.
On failure stop performance testing; retain SHA/build log, full command,
rank/die/core count and complete first error. CPU PASS does not prove MTE event
correctness. `--trace-progress` identifies the failing operator boundary.

## 3. EP8 and multipath preservation

Use the vector library explicitly. Repeat step 2's dtype tests on 8 ranks, with
`--dies 0,0,0,0,1,1,1,1 --group-size 8`, for 1/4/8/16 AIV workers. Run BF16
width 65 at least once; use width 5120 for BF16 and MXFP8. Then:

- L1: remove `--direct-only`, add `--enable-l1 --require-multipath`, width 5120,
  tokens 64, iterations 100. Require alternate payload in BOTH Dispatch and
  Combine and final sequence 700. Test both dispatch dtypes.
- Helper: use `FUSED_VALIDATION.md` step 4's current **pair** fixture, append
  `--library "$PWD/build_vector/libhierarchical_ep.so"` and selected core counts.
  Keep `--manifest`, `--require-multipath --require-no-l1`. Require kind=1 in
  both directions; a uniform fixture with zero splitting is not this test.
- Logical hierarchy: run EP8 with group-size 2 and 4, iterations 6, L1 enabled,
  both dtypes. Do not require splitting for every synthetic pattern.
- Error/count reuse: repeat existing `FUSED_VALIDATION.md` error-injection and
  `--no-reuse-counts` checks with the vector library.

EP8 logical groups test hierarchical semantics but do not establish physical
EP32 inter-machine performance. Physical EP16/32/64/128 remain on-machine
validation items when such hardware is available.

## 4. Full operator performance (NOT matrix_bench)

Start with pure L1, **no helper manifest**, width 5120, topk 6, spread, t64.
Confirm `solver=register_waterfill32` where eligible. Each command below already
performs direct/multipath/multipath/direct; `--library` is recorded in JSON.

```bash
for dtype in mxfp8 bf16; do
  for impl in scalar vector; do
    torchrun --standalone --nproc_per_node=8 benchmark_fused.py \
      --library "$PWD/build_${impl}/libhierarchical_ep.so" \
      --dies 0,0,0,0,1,1,1,1 --group-size 8 --ranks-per-node 8 \
      --dispatch-dtype "$dtype" --tokens 64 --width 5120 --topk 6 \
      --pattern spread --enable-l1 --dispatch-aiv 1 --combine-aiv 1 \
      --warmup 10 --iterations 100 \
      --output "logs/payload/${impl}_${dtype}_t64_c1.json"
  done
 done
```

Next run vector-only at 4/8/16 cores, with distinct output names. Independently
sweep dispatch and combine cores if their best choices differ. Then t8/t256 and
hot/local. Do not force alternate traffic in local or any ineligible pattern.
Repeat scalar/vector comparisons in reversed order within the same idle window
before claiming a gain; one cross-process pair is not enough to remove drift.
Do not mix a manifest/reference-planner result with a no-manifest/register32
result. Run a separate helper+L1 suite if that path set is needed.

Report these separately:

1. scalar-direct vs vector-direct at the SAME core count: payload processing gain;
2. vector 1-core vs vector N-core: scaling, including synchronization cost;
3. vector-direct vs vector-multipath at the SAME core count: net multipath gain;
4. Dispatch, Combine, pair event P50/P95 and host P50, actual alternate bytes,
   planner profile, core count, SHA, dtype, dimensions and library path.

`pair` excludes expert GEMM and quantization (input is prequantized before
benchmark timing). Keep diagonal/self traffic, scale bytes and all replicas;
do not remove work to improve timing. No speedup or <10us planner claim is made
by this branch until hardware results are recorded.

## Implementation invariants

- UB: copies [0,16384), reduction [0,24576), immutable padding [28672,28736).
  Planner starts at 32768; each payload engine drains before barrier/UB reuse.
- Exact GM byte lengths including tails. Core output boundaries remain 512-byte
  aligned; a row may be split between cores but no output byte has two owners.
- Combine processes <=1024 elements per tile, preserves contributor list order,
  starts from FP32 zero, applies weights only in the initial unweighted-input
  stage, and casts to BF16 at the same wire/final boundaries as the reference.
- Input double buffers use MTE2→V / V→MTE2 events. Separate accumulator/output
  banks use V→MTE3 / MTE3→V. Copy banks use MTE2→MTE3 / MTE3→MTE2.
- Fanout builds per-source destination lists in existing scratch memory. Each
  source tile is visited before its destinations, allowing the per-core two-slot
  UB cache to reuse exact-address/exact-size source tiles. Boundary fragments
  may require another load; no assumption that all fanout reads disappear.

## 5. Validation recorded before push (2026-12-03)

Executed on 8.146.225.22 inside `cam_lyw_92` (CANN 9.2 toolchain, no NPU),
not on the Mac CPU:

- Full `build.sh` for vector and scalar: CPU suites, device compilation,
  `CCU_GRAPH_ABI_PASS`, `PAYLOAD_BUILD_ABI_PASS`, `ABI_CHECK PASS`, `BUILD PASS`.
- Shared tiled payload schedules versus the scalar MoE oracle: 41 cases, three
  epochs per case, including logical EP32/64/128 and signed-weight tail cases.
- The same pipeline CPU suite under AddressSanitizer + UndefinedBehaviorSanitizer:
  PASS. This covers host addressing/numerics, not accelerator concurrency.
- Python syntax, shell syntax and `git diff --check`: PASS.

Compiler emits the existing informational NOP-insertion notes at `Await` and
mailbox probe sites; no device compile errors. CANN 9.3 compilation, real MTE
handshakes, BF16 vector rounding, multi-AIV execution and end-to-end performance
remain to be verified using steps 1–4 in `yuanwen_dsk`. No hardware speedup is
claimed by these CPU/build results.

Server-side logs are retained under
`/home/liuyuanwen/profiling/aiv-payload-pipeline-validation-20261203/`.

For complete Dispatch/Combine on the real f3long workload (unequal/zero local tokens), follow [REAL_MOE_VALIDATION.md](REAL_MOE_VALIDATION.md) steps 1–4. Its archive preserves token co-routing and audits against the recovered matrices; it does not invoke the raw matrix microbenchmark.
