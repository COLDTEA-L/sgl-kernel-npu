"""Native vLLM AllToAllV dispatcher vs HEP with matched expert-layout boundaries.

No model weights/GEMM/router, no fabricated traffic matrix, no communication op
replacement. AllToAllV is explicitly selected, NOT claimed to be the scheduler's
default for this token count. See VLLM_BASELINE_VALIDATION.md before running.
"""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import subprocess
import time

from moe_baseline_report import SCOPE, row_hashes, slowest_timings
from topology_config import add_die_arguments, resolve_dies


def source_identity(module):
    path = Path(inspect.getfile(module)).resolve()
    try:
        root = subprocess.check_output(["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
        sha = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        sha = None
    return dict(file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), git_sha=sha)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", required=True, choices=("vllm-alltoallv", "hep-direct", "hep-multipath"))
    p.add_argument("--dispatch-dtype", choices=("bf16", "mxfp8"), default="bf16")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--width", type=int, default=5120)
    p.add_argument("--topk", type=int, default=6)
    p.add_argument("--num-experts", type=int, default=384)
    p.add_argument("--pattern", choices=("spread", "hot", "local"), default="spread")
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--ranks-per-node", type=int, default=8)
    p.add_argument("--dispatch-aiv", type=int, choices=(1, 2, 4, 8, 16), default=4)
    p.add_argument("--combine-aiv", type=int, choices=(1, 2, 4, 8, 16), default=4)
    p.add_argument("--library", required=True, help="same absolute HEP library path in all three reports")
    p.add_argument("--enable-l1", action="store_true")
    p.add_argument("--manifest")
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--output", required=True)
    add_die_arguments(p)
    args = p.parse_args()
    world = int(os.environ["WORLD_SIZE"])
    if min(args.tokens, args.width, args.topk, args.iterations, args.group_size, args.ranks_per_node) < 1 or args.warmup < 0:
        p.error("positive dimensions and nonnegative warmup required")
    if world < 2:
        p.error("this comparison requires at least two ranks")
    if args.num_experts % world or args.num_experts // world < 3:
        p.error("num-experts must divide world with >=3 experts per rank (fixture uses local IDs 0..2)")
    if args.dispatch_dtype == "mxfp8" and args.width % 64:
        p.error("MXFP8 baseline requires width divisible by 64 for a matched scale layout")
    args.dies = resolve_dies(args.die, args.dies, world)
    args.library = str(Path(args.library).resolve())

    import torch
    import torch.distributed as dist
    import torch_npu
    from vllm.config import VllmConfig, set_current_vllm_config

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    # Config context only; no model config/weights are loaded. It provides the
    # default MX scale algorithm (0, as used by DeepSeek) to the real operator.
    with set_current_vllm_config(VllmConfig()):
        from vllm_ascend.device import device_op
        from vllm_ascend.ops.fused_moe import token_dispatcher as native, moe_utils
        from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoETokenDispatchInput
        from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams, MoEMxfpParams
        from vllm_ascend.ops.fused_moe.dataclass.router_input import MoeRouterInput
        from vllm_ascend.quantization.quant_type import QuantType
        from vllm_ascend.quantization.utils import get_dynamic_mx_quant_scale_alg
        from test_distributed import fixture
        from hierarchical_ep import HierarchicalEP

        if get_dynamic_mx_quant_scale_alg() != 0:
            raise RuntimeError("this matched DeepSeek baseline requires native MX scale_alg=0")
        local_experts = args.num_experts // world
        source = {"token_dispatcher": source_identity(native), "device_op": source_identity(device_op),
                  "moe_utils": source_identity(moe_utils),
                  "torch": torch.__version__, "torch_npu": torch_npu.__version__,
                  "vllm": importlib.metadata.version("vllm")}
        # Hashes, rather than installation paths, establish rank consistency.
        source_locations = {k: v["file"] for k, v in source.items() if isinstance(v, dict) and "file" in v}
        for value in source.values():
            if isinstance(value, dict):
                value.pop("file", None)
        source["hccl_env"] = {key: os.environ.get(key) for key in (
            "HCCL_OP_EXPANSION_MODE", "HCCL_ALGO", "HCCL_BUFFSIZE", "TASK_QUEUE_ENABLE", "ASCEND_LAUNCH_BLOCKING")}
        lib_path = Path(args.library)
        source["hep_library_sha256"] = hashlib.sha256(lib_path.read_bytes()).hexdigest()
        source["hep_device_sha256"] = hashlib.sha256((lib_path.parent/"libhep_device.so").read_bytes()).hexdigest()
        source["manifest_sha256"] = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest() if args.manifest else None
        gathered_sources = [None]*world
        dist.all_gather_object(gathered_sources, source)
        if any(v != source for v in gathered_sources):
            raise RuntimeError("rank installations differ; use identical source and versions")
        print("MOE_BASELINE_SOURCE", json.dumps(dict(rank=rank, backend=args.backend, source=source, locations=source_locations)), flush=True)
        x_cpu, routes_cpu, experts_cpu, weights_cpu = fixture(rank, world, args.tokens, args.width, args.topk, 0, args.pattern)
        x = x_cpu.to(torch.bfloat16).npu()
        routes, experts, weights = routes_cpu.npu(), experts_cpu.npu(), weights_cpu.npu()
        topk_ids = (routes*local_experts+experts).int()
        dtype = torch.float8_e4m3fn if args.dispatch_dtype == "mxfp8" else torch.bfloat16
        quant = MoEQuantParams(quant_type=QuantType.W8A8MXFP,
                              mxfp=MoEMxfpParams(act_quant_type=torch.float8_e4m3fn, use_bf16=True)) \
            if args.dispatch_dtype == "mxfp8" else MoEQuantParams()
        routing = MoeRouterInput(expert_map=None, global_redundant_expert_num=0,
                                 mc2_mask=None, apply_router_weight_on_input=False)
        native_input = MoETokenDispatchInput(hidden_states=x, topk_weights=weights,
                                             topk_ids=topk_ids, routing=routing, quant=quant)
        device = x.device
        stream = torch.npu.current_stream()
        hccl_group, ep = None, None
        if args.backend == "vllm-alltoallv":
            hccl_group = dist.new_group(backend="hccl")

            class BoundDispatcher(native.TokenDispatcherWithAll2AllV):
                # Only EP group binding is adapted. All preprocess, permutation,
                # quantization, AllToAllV and combine methods remain upstream.
                @property
                def ep_group(self):
                    return hccl_group

                @property
                def ep_rank(self):
                    return rank

                @property
                def ep_size(self):
                    return world

            dispatcher = BoundDispatcher(top_k=args.topk, num_experts=args.num_experts,
                                         num_local_experts=local_experts)

            def dispatch():
                result = dispatcher.token_dispatch(native_input)
                if result.group_list_type != 1:
                    raise RuntimeError("native group_list ABI changed: expected per-expert counts")
                return result.hidden_states, result.dynamic_scale, result.group_list, result.combine_metadata

            def combine(y, metadata):
                return dispatcher.token_combine(y, metadata)
        else:
            ep = HierarchicalEP(args.tokens, args.width, args.topk,
                                groups=[r//args.group_size for r in range(world)],
                                nodes=[r//args.ranks_per_node for r in range(world)], dies=args.dies,
                                library=args.library, enable_l1=args.enable_l1, manifest=args.manifest,
                                dispatch_dtype=dtype, combine_dtype=torch.bfloat16,
                                direct_only=args.backend == "hep-direct",
                                dispatch_aiv=args.dispatch_aiv, combine_aiv=args.combine_aiv)
            raw = torch.empty((ep.capacity, args.width), dtype=torch.uint8 if dtype == torch.float8_e4m3fn else dtype, device=device)
            raw_ids = torch.empty(ep.capacity, dtype=torch.int32, device=device)
            raw_count = torch.empty(1, dtype=torch.int64, device=device)
            raw_scale = torch.empty((ep.capacity, args.width//32), dtype=torch.uint8, device=device) if quant.is_quant else None
            unsorted_y = torch.empty((ep.capacity, args.width), dtype=torch.bfloat16, device=device)
            final = torch.empty_like(x)

            def dispatch():
                data, scale = (device_op.DeviceOperator.npu_dynamic_quant(x, act_quant_type=dtype, use_mxfp_quant=True)
                               if quant.is_quant else (x, None))
                # Drain torch_npu's producer task queue before the external C API.
                # This integration cost is included, unlike benchmark_fused.py.
                stream.synchronize()
                ep._check(ep.lib.hep_dispatch_v2(ep.handle, stream.npu_stream, data.data_ptr(),
                    routes.data_ptr(), experts.data_ptr(), weights.data_ptr(), 0, raw.data_ptr(),
                    raw_ids.data_ptr(), raw_count.data_ptr(), scale.data_ptr() if scale is not None else 0,
                    raw_scale.data_ptr() if raw_scale is not None else 0))
                stream.synchronize()
                n = int(raw_count.item())
                if not 0 <= n <= ep.capacity:
                    raise RuntimeError(f"invalid HEP expert count {n}")
                ids = raw_ids[:n]
                order = torch.argsort(ids, stable=True).long()
                inverse = torch.argsort(order).long()
                ordered = raw[:n].index_select(0, order)
                if quant.is_quant:
                    ordered = ordered.view(dtype)
                scales = raw_scale[:n].index_select(0, order) if raw_scale is not None else None
                counts = torch.histc(ids, bins=local_experts, min=0, max=local_experts).to(torch.int64)
                return ordered, scales, counts, (inverse, n)

            def combine(y, metadata):
                inverse, n = metadata
                unsorted_y[:n].copy_(y.index_select(0, inverse))
                stream.synchronize()
                ep._check(ep.lib.hep_combine(ep.handle, stream.npu_stream, unsorted_y.data_ptr(), 0, 0, final.data_ptr()))
                return final

        # Independent byte/scale dispatch oracle outside timing. Gather hashes,
        # not full hidden tensors. It also checks expert grouping, not just sums.
        oracle_data, oracle_scale = (device_op.DeviceOperator.npu_dynamic_quant(x, act_quant_type=dtype, use_mxfp_quant=True)
                                     if quant.is_quant else (x, None))
        source_hashes = row_hashes(oracle_data.view(torch.uint8).cpu().numpy(),
                                  oracle_scale.view(torch.uint8).reshape(args.tokens, -1).cpu().numpy()
                                  if oracle_scale is not None else None)
        inventory = dict(routes=routes_cpu.tolist(), experts=experts_cpu.tolist(), hashes=source_hashes,
                         weights=weights_cpu.tolist())
        inventories = [None]*world
        dist.all_gather_object(inventories, inventory)
        workload_hash = hashlib.sha256(json.dumps(inventories, sort_keys=True).encode()).hexdigest()
        received, scale, counts, meta = dispatch()
        torch.npu.synchronize()
        if received.dtype != dtype or received.shape[1] != args.width:
            raise RuntimeError("native dispatch dtype/width differs from requested contract")
        counts_cpu = [int(v) for v in counts.cpu().tolist()]
        if len(counts_cpu) != local_experts or any(v < 0 for v in counts_cpu) or sum(counts_cpu) != received.shape[0]:
            raise RuntimeError("invalid expert group counts")
        ordered_ids = [e for e, n in enumerate(counts_cpu) for _ in range(n)]
        actual_hashes = row_hashes(received.view(torch.uint8).cpu().numpy(),
                                  scale.view(torch.uint8).reshape(received.shape[0], args.width//32).cpu().numpy()
                                  if scale is not None else None)
        expected = [(inv["experts"][t][k], inv["hashes"][t]) for inv in inventories
                    for t in range(args.tokens) for k in range(args.topk) if inv["routes"][t][k] == rank]
        if sorted(zip(ordered_ids, actual_hashes)) != sorted(expected):
            raise RuntimeError("dispatch payload/scale/expert grouping mismatch")
        # Expert-specific constants detect incorrect inverse permutation and
        # weighted combine. No GEMM is included; preallocation is outside timing.
        expert_values = torch.tensor([(rank*local_experts+e+1)*.125 for e in ordered_ids], dtype=torch.bfloat16, device=device)
        expert_output = expert_values[:, None].expand(-1, args.width).contiguous()
        result = combine(expert_output, meta)
        torch.npu.synchronize()
        expected_output = (((routes_cpu*local_experts+experts_cpu+1).float()*.125)*weights_cpu).sum(-1)
        torch.testing.assert_close(result.cpu().float(), expected_output[:, None].expand(-1, args.width), rtol=.008, atol=.03125)
        if expert_output.untyped_storage().nbytes() != expert_output.numel()*expert_output.element_size():
            raise RuntimeError("native combine consumed the reusable expert buffer; stop and adapt ownership before timing")
        if ep:
            ep.synchronize()
        print(f"MOE_BASELINE_CORRECT rank={rank} backend={args.backend} received={len(ordered_ids)}", flush=True)
        del received, scale, counts, meta, result

        # Same caller-stream boundaries for all backends. Event intervals include
        # host submission gaps; host_pair additionally includes final synchronization.
        events = [torch.npu.Event(enable_timing=True) for _ in range(3)]
        samples = []
        dist.barrier()
        for iteration in range(args.warmup+args.iterations):
            torch.npu.synchronize()
            started = time.perf_counter_ns()
            events[0].record(stream)
            received, scale, counts, meta = dispatch()
            events[1].record(stream)
            result = combine(expert_output, meta)
            events[2].record(stream)
            torch.npu.synchronize()
            wall = (time.perf_counter_ns()-started)/1000
            if iteration >= args.warmup:
                samples.append([events[0].elapsed_time(events[1])*1000,
                                events[1].elapsed_time(events[2])*1000,
                                events[0].elapsed_time(events[2])*1000, wall])
            if iteration == args.warmup+args.iterations-1:
                torch.testing.assert_close(result.cpu().float(), expected_output[:, None].expand(-1, args.width), rtol=.008, atol=.03125)
            del received, scale, counts, meta, result
        metrics, status, alternate = None, None, [0, 0]
        if ep:
            status, metrics = ep.synchronize(), ep.execution_metrics()
            if status["sequence"] != (1+args.warmup+args.iterations)*ep.pair_epochs:
                raise RuntimeError("HEP sequence did not cover every dispatch/combine pair")
            if metrics["plan_calls"] != int(args.backend == "hep-multipath"):
                raise RuntimeError("HEP planner mode does not match benchmark backend")
            # state relay_bytes accumulates both planned stages of the current
            # dispatch/combine pair; metrics is reset at combine entry.
            alternate[1] = sum(metrics["relay_bytes"])
            alternate[0] = status["relay_bytes"]-alternate[1]
            if args.backend == "hep-direct" and any(alternate):
                raise RuntimeError("direct baseline unexpectedly published alternate payload")
        ranks = [None]*world
        dist.all_gather_object(ranks, dict(samples=samples, metrics=metrics, status=status, alternate_bytes=alternate))
        if rank == 0:
            config = vars(args).copy();config["world"] = world
            report = dict(scope=SCOPE, status="MEASURED_CORRECT", backend=args.backend, config=config,
                          selection="explicit_backend_not_scheduler_auto", source=source, source_locations=source_locations,
                          harness_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), workload_hash=workload_hash,
                          timings=slowest_timings(ranks), ranks=ranks,
                          alternate_bytes=[sum(r["alternate_bytes"][i] for r in ranks) for i in range(2)],
                          excludes=["router_topk", "expert_GEMM", "shared_experts", "model_scheduler"],
                          includes=["counts", "quantization_if_mxfp8", "scale_exchange", "expert_sort", "inverse_sort", "weighted_combine", "host_integration"])
            target = Path(args.output);target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(report, indent=2)+"\n")
            print("MOE_BASELINE_RESULT", json.dumps(dict(backend=args.backend, timings=report["timings"], output=str(target))), flush=True)
        if ep:
            ep.close()
        if hccl_group is not None:
            dist.destroy_process_group(hccl_group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
