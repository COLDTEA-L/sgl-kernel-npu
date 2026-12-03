# vLLM Ascend AllToAllV baseline alongside HEP direct/multipath

> 新的真实路由、自动选择原生基线及持久化上下文测试，请执行 [MOE_NATIVE_REPLAY_VALIDATION.md](MOE_NATIVE_REPLAY_VALIDATION.md) 第 1–4 步。本页保留为旧版隔离/强制基线诊断，不再作为本次全量测试入口。

Use branch `feature/aiv-payload-pipeline`. This adds a **separate** matched-boundary
benchmark; it does not replace `benchmark_fused.py` or the real-matrix benchmark.
The reviewed native ABI is the dataclass-based `TokenDispatcherWithAll2AllV` in
vLLM Ascend `56debc194`. The hardware run uses the actual installed implementation
and records its source hashes/revision. No model weights are needed or loaded.

## What is measured

Three explicitly selected backends:

- `vllm-alltoallv`: inherit the installed `TokenDispatcherWithAll2AllV`; override
  ONLY its EP group/rank/size properties to bind a real HCCL process group.
  All count exchange, permutation, dynamic quantization, scale/payload AllToAllV,
  expert ordering and weighted unpermutation are the real upstream methods.
- `hep-direct`: our operator plus the necessary Python integration adapter.
- `hep-multipath`: exactly the same adapter, with multi-path planning enabled.

The common input is BF16 hidden states and precomputed routes/weights. Dispatch
ends at **expert-sorted payload, scales and per-expert counts**. Combine starts
with expert-sorted BF16 results and ends at the source token's weighted result.
For HEP the benchmark includes quantization, count readback, sorting/scales
permutation and inverse permutation, which the raw C API benchmark excludes.
The HEP buffers are preallocated; native allocation behavior is left intact.
This measures their current integration costs, not identical allocation strategies.

The measured pair excludes router top-k, actual expert GEMM, shared experts,
model scheduler and startup. Expert-specific constant outputs are prepared
outside timing. Therefore call this a **production token-dispatcher baseline**,
not full model/MoE-layer throughput. No claim of production-default selection is
made: small batches may default to MC2, and fused configurations can select
FUSED_MC2. Do not relabel forced AllToAllV as MC2 or automatic selection.

All three use the existing synthetic `fixture()` (spread/hot/local), NOT the
259 real-route matrices. `num-experts=384` supplies 48 local experts at EP8,
but that fixture exercises local expert IDs 0..2. Logical expert IDs are
`destination_rank * local_experts + local_expert_id`; route multiplicity is
preserved. Real-route/model benchmarks remain a separate follow-up.

## 1. Source/API check and build

Preserve any local changes. Fetch the new branch explicitly, then fast-forward:

```bash
git fetch origin +refs/heads/feature/aiv-payload-pipeline:refs/remotes/origin/feature/aiv-payload-pipeline
git switch feature/aiv-payload-pipeline
git merge --ff-only origin/feature/aiv-payload-pipeline
git rev-parse HEAD
cd examples/a5_hierarchical_ep
source /usr/local/Ascend/cann/set_env.sh
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
mkdir -p logs/native_baseline
python3 -m py_compile benchmark_moe_baselines.py moe_baseline_report.py
python3 test_moe_baseline_report.py
```

Use the existing `yuanwen_dsk` vLLM + vLLM Ascend + torch_npu installation and
CANN 9.3. Do not install/downgrade packages just to bypass an import/API failure.
Find the source actually imported by that Python:

```bash
VLLM_ASCEND_ROOT=$(python3 -c 'import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec("vllm_ascend").origin).resolve().parent.parent)')
python3 check_vllm_baseline_source.py "$VLLM_ASCEND_ROOT"
```

Require `SOURCE_CONTRACT_PASS`. This only checks source signatures/fields;
import and NPU operator availability are checked by step 2. If it fails, retain
the installed version/path and traceback; do not replace native ops with mocks
or a hand-written AllToAll to claim this baseline passed.

Build `build_vector` with PAYLOAD_PIPELINE_VALIDATION step 1 if needed, and finish
that document's correctness steps before trusting HEP numbers. This benchmark
uses `--library "$PWD/build_vector/libhierarchical_ep.so"`; the same path is
recorded in all three backend runs, including native runs where it is not loaded.

## 2. Two-card smoke: native first, then HEP

Use idle physical cards 0/1, established HCCL NIC/IP settings, and dies `0,0`.
Keep all communication tuning variables identical across backends. The script
creates a Gloo control group and a native HCCL group only for the native backend.

```bash
set -euo pipefail
for dtype in bf16 mxfp8; do
  for backend in vllm-alltoallv hep-direct hep-multipath; do
    torchrun --standalone --nproc_per_node=2 benchmark_moe_baselines.py \
      --backend "$backend" --dispatch-dtype "$dtype" \
      --library "$PWD/build_vector/libhierarchical_ep.so" \
      --dies 0,0 --group-size 2 --tokens 8 --width 5120 --num-experts 384 \
      --dispatch-aiv 1 --combine-aiv 1 --warmup 2 --iterations 3 \
      --output "logs/native_baseline/smoke_${backend}_${dtype}.json" \
      2>&1 | tee "logs/native_baseline/smoke_${backend}_${dtype}.log"
  done
 done
```

Require `MOE_BASELINE_SOURCE`, every rank's `MOE_BASELINE_CORRECT`, and final
`MOE_BASELINE_RESULT`. Correctness checks exact payload+scale row hashes paired
with expert identity, counts/layout, and weighted Combine against an independent
CPU reference. Different hierarchical BF16 rounding is checked with explicit
tolerance, not asserted bit-identical. No positive splitting is required for
this two-card/no-L1 smoke test.

A failure is a failed baseline, not a performance result. Preserve the full
traceback and first failed operator. The no-NPU development Docker does not
have vLLM installed, so native runtime execution is not pre-validated there.

## 3. EP8 three-way performance with common boundaries

Enable all 8 idle cards. First use spread/t64, pure L1 and **no helper manifest**.
Use the same AIV tier in all commands' metadata, even though native manages its
own kernels. Keep `num-experts=384`, width=5120, topk=6 and identical dtype.

Run forward then reverse backend order to expose time drift:

```bash
set -euo pipefail
for dtype in bf16 mxfp8; do
  run=0
  for backend in vllm-alltoallv hep-direct hep-multipath hep-multipath hep-direct vllm-alltoallv; do
    torchrun --standalone --nproc_per_node=8 benchmark_moe_baselines.py \
      --backend "$backend" --dispatch-dtype "$dtype" \
      --library "$PWD/build_vector/libhierarchical_ep.so" \
      --dies 0,0,0,0,1,1,1,1 --group-size 8 --ranks-per-node 8 \
      --tokens 64 --width 5120 --topk 6 --num-experts 384 --pattern spread \
      --enable-l1 --dispatch-aiv 4 --combine-aiv 4 --warmup 10 --iterations 100 \
      --output "logs/native_baseline/run${run}_${backend}_${dtype}.json" \
      2>&1 | tee "logs/native_baseline/run${run}_${backend}_${dtype}.log"
    run=$((run+1))
  done
  python3 moe_baseline_report.py logs/native_baseline/run*_${dtype}.json \
    --output "logs/native_baseline/comparison_${dtype}.json"
 done
```

Use separate output directories for t8/t256, other core tiers or hot/local.
The comparator refuses mixed scopes, shapes, routes, binaries, source revisions
or communication settings. Timings use the slowest rank **per iteration** and
report event P50/P95 plus host-pair P50/P95. Event intervals include CPU submission
gaps; do not call them pure kernel execution time. `host_pair` includes enqueue,
API-side CPU work and final synchronization.

Report separately:

1. HEP-direct vs native AllToAllV: whole implementation/integration comparison;
2. HEP-multipath vs native AllToAllV: total improvement/regression;
3. HEP-multipath vs HEP-direct: marginal multi-path effect.

Require `multipath_selected_both_directions=true` before claiming a two-direction
multi-path result. Zero-split results remain valid negative/control results.
This repeated-run comparison is not a statistical significance test.

## 4. Scope limitations and next integration step

Do not combine these JSONs with `benchmark_fused.py`: the latter excludes MX
quantization and expert-order adaptation. Do not compare with `matrix_bench.py`
as if it were full Dispatch/Combine. Keep those two scripts for internal
optimization/transport ablations.

HEP's Python sort/unsort and count synchronization are explicit adapter costs;
a future operator may fuse them, but do not subtract estimated time now. Native
and HEP differ in BF16 rounding stages and wire record format; check numerical
tolerance and actual byte counts rather than assuming identical traffic.

To claim a default model baseline, additionally retain the real model's
`moe_comm_type`, token capacity, quantization and fused-MC2 configuration. This
script intentionally does not implement a fake MC2 communicator/model context.
If the serving run chooses MC2/FUSED_MC2, benchmark that actual path separately.
EP8 results do not establish EP32 cross-machine performance; multi-node torchrun
can use the same harness with real node/die maps when that hardware is available.

This harness binds all torchrun ranks as a TP=1-style EP group. It does not
benchmark TP sequence-parallel prepare/finalize or model-level shared-expert
work. MXFP8 uses the native MXFP quantization settings with scale_alg=0; the
quantization enum selects the activation communication format, not a measured
expert-weight/GEMM implementation.

## Development checks recorded (2026-12-03)

On server Docker `cam_lyw_92`: Python compilation and CLI help PASS; four CPU
report tests PASS (slowest-rank aggregation, boundary/config/source mismatch
rejection, separate three-way comparisons and zero-split labeling). Static source
contract PASS against server vLLM Ascend `56debc194`, token dispatcher SHA256
`1dcfd8181cb2d34c584d8336c3379dbeefba75c0bf664f924063701b93295cbb`.
The Docker has no installed vLLM and no NPU: importing/running the native backend
and all device comparisons remain unverified. No performance result is claimed.
No C++ operator or CCU transport change is included in this baseline addition.
