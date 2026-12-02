"""Preallocated C API benchmark. Run correctness tests before this script.

ACL events run on the caller stream and cover the fused AIV's CCU completion
handshake. Host wall time includes enqueue + stream synchronization. Neither
metric includes MX quantization, expert GEMMs, allocation, initialization or
the correctness adapter's producer synchronization. No speedup is assumed.
"""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist
import torch_npu

from hierarchical_ep import HierarchicalEP
from planner_checks import check_node_plans
from test_distributed import fixture
from traffic_matrix import load_matrix_steps, routes_from_matrix, step_stats, tokens_for_step
from topology_config import add_die_arguments, resolve_dies


def distribution(values):
    ordered = sorted(values)
    return dict(p50_us=statistics.median(ordered),
                p90_us=ordered[min(len(ordered)-1, int(len(ordered)*.9))],
                mean_us=statistics.mean(ordered))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--width", type=int, default=5120)
    p.add_argument("--topk", type=int, default=6)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--ranks-per-node", type=int, default=8)
    p.add_argument("--dispatch-dtype", choices=("mxfp8", "bf16"), default="mxfp8")
    p.add_argument("--pattern", choices=("spread", "hot", "local"), default="spread")
    p.add_argument("--matrix-steps", help="steps JSON: list of 8x8 row-major record matrices; "
                   "replays captured traffic instead of --pattern")
    p.add_argument("--matrix-step", type=int, default=0, help="which step to replay")
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--enable-l1", action="store_true")
    p.add_argument("--manifest")
    p.add_argument("--max-paths", type=int, default=8)
    p.add_argument("--background-bytes", type=int, default=0)
    p.add_argument("--require-multipath", action="store_true")
    p.add_argument("--output", default="logs/fused_benchmark.json")
    p.add_argument("--dispatch-aiv", type=int, choices=(1, 2, 4, 8, 16), default=1)
    p.add_argument("--combine-aiv", type=int, choices=(1, 2, 4, 8, 16), default=1)
    p.add_argument("--no-reuse-counts", action="store_true", help="re-exchange Combine counts for a matched baseline")
    add_die_arguments(p)
    args = p.parse_args()
    if min(args.tokens, args.width, args.topk, args.group_size, args.ranks_per_node, args.iterations) <= 0 or min(args.warmup, args.background_bytes) < 0:
        p.error("positive dimensions/iterations and nonnegative warmup/background required")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    dies = resolve_dies(args.die, args.dies, world)
    acl = C.CDLL("libascendcl.so", mode=C.RTLD_GLOBAL)
    ptr, uint = C.c_void_p, C.c_uint32
    acl.aclrtCreateEventWithFlag.argtypes = [C.POINTER(ptr), uint]
    acl.aclrtRecordEvent.argtypes = [ptr, ptr]
    acl.aclrtDestroyEvent.argtypes = [ptr]
    acl.aclrtSynchronizeStreamWithTimeout.argtypes = [ptr, C.c_int32]
    acl.aclrtEventElapsedTime.argtypes = [C.POINTER(C.c_float), ptr, ptr]

    def check(rc):
        if rc:
            raise RuntimeError(f"ACL benchmark call rc={rc}")

    def elapsed(start, end):
        value = C.c_float()
        check(acl.aclrtEventElapsedTime(C.byref(value), start, end))
        return value.value * 1000

    events = [ptr(), ptr(), ptr()]
    for event in events:
        check(acl.aclrtCreateEventWithFlag(C.byref(event), 8))  # ACL_EVENT_TIME_LINE
    matrix_info = None   # populated only when --matrix-steps replays a capture
    if args.matrix_steps:
        # Replay a captured 8x8 traffic matrix. The routing table is rebuilt so
        # the per-edge record counts match the measurement; payload stays
        # synthetic, so this measures the operator under real traffic shape.
        steps = load_matrix_steps(Path(args.matrix_steps))
        if not 0 <= args.matrix_step < len(steps):
            p.error(f"--matrix-step {args.matrix_step} outside 0..{len(steps)-1}")
        matrix = steps[args.matrix_step]
        stats = step_stats(matrix, world)
        # Layout limit is shared by every rank so the index stride agrees;
        # ranks with a smaller row simply emit fewer records.
        max_rows = max(stats["rows"])
        args.tokens = max(1, (max_rows + args.topk - 1) // args.topk)
        x, _, experts, weights = fixture(rank, world, args.tokens, args.width, args.topk, 0, "spread")
        routes = routes_from_matrix(matrix, rank, args.tokens, args.topk, world, seed=args.matrix_step)
        matrix_info = dict(steps=len(steps), step=args.matrix_step, rows=stats["rows"],
                           cols=stats["cols"], total=stats["total"],
                           offdiag_total=stats["offdiag_total"], max_edge=stats["max_edge"],
                           layout_tokens=args.tokens, row_budget=stats["rows"][rank])
        if rank == 0:
            print("HEP_MATRIX_REPLAY " + json.dumps(matrix_info, sort_keys=True), flush=True)
    else:
        x, routes, experts, weights = fixture(rank, world, args.tokens, args.width, args.topk, 0, args.pattern)
    x = x.to(torch.bfloat16).npu()
    scale = None
    dtype = torch.bfloat16
    if args.dispatch_dtype == "mxfp8":
        dtype = torch.float8_e4m3fn
        x, scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=dtype, block_size=32, scale_alg=0)
        scale = scale.view(torch.uint8).reshape(args.tokens, -1)
    routes, experts, weights = routes.npu(), experts.npu(), weights.npu()
    background = torch.tensor([args.background_bytes]*2, dtype=torch.int64, device="npu")
    runs = []
    # ABBA order reduces sensitivity to warming/drift. These are fresh contexts;
    # there is no dynamic policy mutation while a CCU program is in flight.
    for policy in ("direct", "multipath", "multipath", "direct"):
        ep = HierarchicalEP(args.tokens, args.width, args.topk,
            [r//args.group_size for r in range(world)], [r//args.ranks_per_node for r in range(world)],
            dies=dies, max_paths=args.max_paths, enable_l1=args.enable_l1, manifest=args.manifest,
            dispatch_dtype=dtype, combine_dtype=torch.bfloat16, direct_only=policy == "direct", dispatch_aiv=args.dispatch_aiv,
            combine_aiv=args.combine_aiv, reuse_counts=not args.no_reuse_counts)
        output = torch.empty((ep.capacity, args.width), dtype=torch.uint8 if scale is not None else dtype, device="npu")
        ids = torch.empty(ep.capacity, dtype=torch.int32, device="npu")
        count = torch.empty(1, dtype=torch.int64, device="npu")
        output_scale = torch.empty((ep.capacity, (args.width+63)//64*2), dtype=torch.uint8, device="npu") if scale is not None else None
        # Synthetic expert results isolate communication/packing/reduction cost.
        # A real GMM is deliberately not part of this microbenchmark.
        expert_output = torch.ones((ep.capacity, args.width), dtype=torch.bfloat16, device="npu")
        combined = torch.empty((args.tokens, args.width), dtype=torch.bfloat16, device="npu")
        stream = ep._stream()  # drain torch_npu producer queue once, outside timing
        rows = []
        dist.barrier()
        for iteration in range(args.warmup+args.iterations):
            started = time.perf_counter_ns()
            check(acl.aclrtRecordEvent(events[0], stream))
            ep._check(ep.lib.hep_dispatch_v2(ep.handle, stream, x.data_ptr(), routes.data_ptr(),
                experts.data_ptr(), weights.data_ptr(), background.data_ptr(), output.data_ptr(),
                ids.data_ptr(), count.data_ptr(), scale.data_ptr() if scale is not None else 0,
                output_scale.data_ptr() if output_scale is not None else 0))
            check(acl.aclrtRecordEvent(events[1], stream))
            ep._check(ep.lib.hep_combine(ep.handle, stream, expert_output.data_ptr(), background.data_ptr(), 0, combined.data_ptr()))
            check(acl.aclrtRecordEvent(events[2], stream))
            check(acl.aclrtSynchronizeStreamWithTimeout(stream, 30000))
            wall = (time.perf_counter_ns()-started)/1000
            if iteration >= args.warmup:
                rows.append([elapsed(events[0], events[1]), elapsed(events[1], events[2]),
                             elapsed(events[0], events[2]), wall])
        status = ep.synchronize()
        metrics = ep.execution_metrics()
        assert status["sequence"] == (args.warmup+args.iterations)*(8 if args.no_reuse_counts else 7)
        assert metrics["plan_calls"] == (0 if policy == "direct" else 1)
        assert metrics["count_rounds"] == (2 if args.no_reuse_counts else 0)
        assert metrics["control_rounds"] == (0 if args.no_reuse_counts else 1)
        assert metrics["aiv_blocks"] == args.combine_aiv
        gathered = [None]*world
        dist.all_gather_object(gathered, dict(samples=rows, metrics=metrics, status=status, combine_plan=ep.debug_plan()))
        check_node_plans([g['metrics'] for g in gathered])
        if rank == 0:
            # Use the slowest rank per sample, not a selected fast rank.
            slowest = [[max(g["samples"][i][j] for g in gathered) for j in range(4)] for i in range(args.iterations)]
            record = dict(policy=policy, world=world,
                combine_direct_bytes=sum(p['direct_bytes'] for g in gathered for p in g['combine_plan']),
                combine_alternate_bytes=sum(p['alternate_bytes'] for g in gathered for p in g['combine_plan']),
                node_plans=list({g['metrics']['plan_node']: dict(node=g['metrics']['plan_node'],
                    before=g['metrics']['model_peak_before'], after=g['metrics']['model_peak_after'],
                    accepted=g['metrics']['plan_accepted'], moves=g['metrics']['node_alternate_flows'],
                    half_split_peak=g['metrics']['half_split_peak'], policy=g['metrics']['selected_policy'])
                    for g in gathered}.values()),
                timings={name:distribution([row[j] for row in slowest]) for j, name in enumerate(("dispatch", "combine", "pair", "host_pair"))},
                alternate_flows=sum(g["status"]["relay_flows"] for g in gathered),
                combine_alternate_flows=sum(sum(g["metrics"]["relay_flows"]) for g in gathered),
                dispatch_alternate_flows=sum(g["status"]["relay_flows"]-sum(g["metrics"]["relay_flows"]) for g in gathered), ranks=gathered)
            runs.append(record)
            print("HEP_BENCH_RUN", json.dumps({k:v for k,v in record.items() if k != "ranks"}), flush=True)
        ep.close()
        dist.barrier()
    for event in events:
        check(acl.aclrtDestroyEvent(event))
    failed = 0
    if rank == 0:
        comparison = {}
        for name in ("dispatch", "combine", "pair", "host_pair"):
            direct = statistics.mean(r["timings"][name]["p50_us"] for r in runs if r["policy"] == "direct")
            multi = statistics.mean(r["timings"][name]["p50_us"] for r in runs if r["policy"] == "multipath")
            comparison[name] = dict(direct_p50_us=direct, multipath_p50_us=multi,
                latency_reduction_pct=100*(1-multi/direct) if direct else None)
        failed = int(args.require_multipath and any(min(r["dispatch_alternate_flows"], r["combine_alternate_flows"]) == 0 for r in runs if r["policy"] == "multipath"))
        result = dict(config=vars(args), comparison=comparison, runs=runs,
                      traffic_matrix=matrix_info,
                      status="NO_ALTERNATE_PAYLOAD" if failed else "MEASURED")
        target = Path(args.output); target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2)+"\n")
        print("HEP_BENCH_RESULT", json.dumps(dict(comparison=comparison, output=str(target), status=result["status"])), flush=True)
    flag = torch.tensor(failed)
    dist.broadcast(flag, src=0)
    dist.destroy_process_group()
    if flag.item():
        raise RuntimeError("multipath benchmark selected zero alternate payload; no multipath claim is valid")


if __name__ == "__main__":
    main()
