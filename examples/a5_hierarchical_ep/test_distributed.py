"""Run with torchrun. Gloo carries startup data/test assertions, never plans."""
import argparse
from datetime import timedelta
import json
import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from hierarchical_ep import HierarchicalEP
from planner_checks import check_node_plans
from topology_config import add_die_arguments, resolve_dies


def fixture(rank, world, tokens, width, topk, epoch, mode):
    t = torch.arange(tokens)[:, None]
    k = torch.arange(topk)[None, :]
    x = (rank*11 + t*3 + torch.arange(width)[None, :] + epoch).float() * .125
    routes = (rank*3 + t + k//2 + epoch) % world
    if mode == "hot":
        routes = torch.zeros_like(routes)
    elif mode == "pair":
        # Only 0 -> 1 is remote. Other ranks have self work, leaving helper
        # edges idle. Combine returns the same records on 1 -> 0.
        routes = torch.full_like(routes, 1 if rank == 0 else rank)
    elif mode == "local":
        routes = torch.full_like(routes, rank)
    experts = (k % 3).expand(tokens, topk).clone().int()
    weights = ((k+1).float() * .03125).expand(tokens, topk).clone()
    return x, routes.int(), experts, weights


def dequantize(payload, scales, width):
    values = payload.float()
    if scales is not None:
        factors = torch.exp2(scales.reshape(scales.shape[0], -1).float()-127)
        values = values * factors.repeat_interleave(32, dim=-1)[:, :width]
    return values


def reference_combine(x, routes, experts, weights, world, group_size, dtype, source_rank):
    # Independent hierarchical oracle, including both BF16 wire rounding points.
    result = torch.zeros_like(x)
    for t in range(x.shape[0]):
        primary = {}
        for d in range(world):
            local = torch.zeros_like(x[t])
            present = False
            for k in range(routes.shape[1]):
                if int(routes[t, k]) == d:
                    present = True
                    value = (x[t]*(int(experts[t, k])+1)+d*.25).to(dtype).float()
                    local += value * weights[t, k]
            if present:
                owner = next(int(r) for r in routes[t] if int(r)//group_size == d//group_size)
                if d//group_size == source_rank//group_size:
                    owner = source_rank
                primary.setdefault(owner, torch.zeros_like(x[t]))
                primary[owner] += local.to(dtype).float()
        for owner in sorted(primary):
            result[t] += primary[owner].to(dtype).float()
    return result.to(dtype)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--ranks-per-node", type=int, default=8)
    p.add_argument("--tokens", type=int, default=4)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--topk", type=int, default=6)
    p.add_argument("--iterations", type=int, default=6)
    p.add_argument("--pattern", choices=("cycle", "spread", "hot", "local", "pair"), default="cycle")
    p.add_argument("--library", help="absolute path to scalar/vector build libhierarchical_ep.so")
    p.add_argument("--expect-single-group",type=int,choices=(0,1),help="assert the runtime-selected transport schedule")
    p.add_argument("--dispatch-aiv", type=int, choices=(1, 2, 4, 8, 16), default=1)
    p.add_argument("--combine-aiv", type=int, choices=(1, 2, 4, 8, 16), default=1)
    p.add_argument("--mailbox-probe-rounds", type=int, default=0, help="1..64 local handshakes, then exit; no Dispatch")
    p.add_argument("--trace-progress", action="store_true", help="print host stage boundaries; no timing claims")
    p.add_argument("--no-reuse-counts", action="store_true", help="re-exchange Combine counts for a matched baseline")
    add_die_arguments(p)
    p.add_argument("--enable-l1", action="store_true")
    p.add_argument("--manifest")
    p.add_argument("--max-paths", type=int, default=8)
    p.add_argument("--require-multipath", action="store_true")
    p.add_argument("--require-no-alternate", action="store_true", help="planner still runs, but both directions must publish zero alternate bytes")
    p.add_argument("--require-no-l1", action="store_true", help="assert no optional L1 payload in either planned stage")
    p.add_argument("--background-bytes", type=int, default=0)
    p.add_argument("--inject", choices=("invalid_rank", "capacity", "combine_background"))
    p.add_argument("--dispatch-dtype", choices=("fp32", "bf16", "mxfp8"), default="mxfp8")
    p.add_argument("--combine-dtype", choices=("fp32", "bf16"), default="bf16")
    p.add_argument("--direct-only", action="store_true", help="same fused engine with optional paths disabled")
    p.add_argument("--signed-inputs", action="store_true", help="alternate input/weight signs to exercise vector cancellation")
    p.add_argument("--prequantized", action="store_true", help="pass FP8+scale instead of BF16 to the MX dispatch adapter")
    args = p.parse_args()
    if not 0 <= args.mailbox_probe_rounds <= 64 or (args.mailbox_probe_rounds and args.inject):
        p.error("mailbox probe requires 1..64 rounds and no error injection")
    if args.require_no_alternate and args.require_multipath:
        p.error("cannot require both zero and nonzero alternate payload")
    if args.pattern == "pair" and int(os.environ["WORLD_SIZE"]) < 2:
        p.error("pair pattern requires at least two ranks")
    if args.direct_only and args.require_multipath:
        p.error("direct-only cannot require multipath")
    if args.prequantized and args.dispatch_dtype != "mxfp8":
        p.error("--prequantized requires --dispatch-dtype mxfp8")
    dtypes = dict(fp32=torch.float32, bf16=torch.bfloat16, mxfp8=torch.float8_e4m3fn)
    dispatch_dtype, combine_dtype = dtypes[args.dispatch_dtype], dtypes[args.combine_dtype]
    if min(args.group_size, args.ranks_per_node, args.iterations) <= 0 or args.background_bytes < 0:
        p.error("positive group sizes/iterations and nonnegative background required")
    try:
        dies = resolve_dies(args.die, args.dies, int(os.environ["WORLD_SIZE"]))
    except ValueError as error:
        p.error(str(error))
    local = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local)
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    rank, world = dist.get_rank(), dist.get_world_size()
    print("HEP_DIE_CONFIG", json.dumps(dict(rank=rank, local_rank=local,
          local_die=dies[rank], dies=dies)), flush=True)
    ep = HierarchicalEP(args.tokens, args.width, args.topk,
                        groups=[r//args.group_size for r in range(world)],
                        nodes=[r//args.ranks_per_node for r in range(world)],
                        dies=dies, library=args.library, max_paths=args.max_paths,
                        capacity=1 if args.inject == "capacity" else None,
                        enable_l1=args.enable_l1, manifest=args.manifest,
                        dispatch_dtype=dispatch_dtype, combine_dtype=combine_dtype, direct_only=args.direct_only, dispatch_aiv=args.dispatch_aiv,
                        combine_aiv=args.combine_aiv, reuse_counts=not args.no_reuse_counts)
    if args.expect_single_group is not None and ep.schedule['single_group']!=args.expect_single_group:
        raise RuntimeError(f'unexpected execution schedule: {ep.schedule}')
    print("HEP_DTYPE_PROFILE", json.dumps(dict(rank=rank, dispatch=args.dispatch_dtype,
          combine=args.combine_dtype, record_bytes=ep.record_bytes())), flush=True)
    if args.mailbox_probe_rounds:
        report = ep.mailbox_probe(args.mailbox_probe_rounds)
        print("HEP_MAILBOX_PROBE_PASS", json.dumps(dict(rank=rank, **report)), flush=True)
        dist.barrier()
        ep.close()
        if rank == 0:
            print(f"HEP_MAILBOX_SUITE_PASS world={world} rounds={args.mailbox_probe_rounds} peer_payload=0", flush=True)
        dist.destroy_process_group()
        return
    background = torch.tensor([args.background_bytes]*2, dtype=torch.int64, device="npu")
    def progress(epoch, stage):
        if args.trace_progress:
            print("HEP_HOST_PROGRESS", json.dumps(dict(rank=rank, epoch=epoch, stage=stage)), flush=True)
    relay_total = [0, 0]
    if args.inject:
        data = list(fixture(rank, world, args.tokens, args.width, args.topk, 0, "spread"))
        if args.inject == "invalid_rank" and rank == 0:
            data[1][0, 0] = world
        data[0] = data[0].to(torch.bfloat16 if args.dispatch_dtype == "mxfp8" else dispatch_dtype)
        received, _, _ = ep.dispatch(*(v.npu() for v in data))
        if args.inject == "combine_background":
            ep.synchronize()
            # An error discovered AFTER Dispatch must propagate through the
            # small Combine control and its payload-only return handshake.
            bad_background = torch.tensor([-1 if rank == 0 else 0, 0], dtype=torch.int64, device="npu")
            expert_output = torch.zeros((ep.capacity, args.width), dtype=combine_dtype, device="npu")
            ep.combine(expert_output, l1_background=bad_background)
        caught = 0
        try:
            ep.synchronize()
        except RuntimeError as error:
            expected = 2 if args.inject == "capacity" else 1
            if f"status=[{expected}," not in str(error):
                raise
            caught = 1
        all_caught = torch.tensor(caught)
        dist.all_reduce(all_caught)
        assert all_caught.item() == world, "error must reach every rank"
        ep.close()
        if rank == 0:
            print(f"HEP_EXPECTED_ERROR_PASS {args.inject}", flush=True)
        dist.destroy_process_group()
        return
    for epoch in range(args.iterations):
        mode = ("spread", "hot", "local")[epoch % 3] if args.pattern == "cycle" else args.pattern
        x, routes, experts, weights = fixture(rank, world, args.tokens, args.width, args.topk, epoch, mode)
        if args.signed_inputs:
            x *= torch.where(torch.arange(args.width) % 2 == 0, 1.0, -1.0)
            weights *= torch.where(torch.arange(args.topk) % 2 == 0, 1.0, -1.0)
        if args.dispatch_dtype == "mxfp8":
            # Different block magnitudes detect lost, swapped or incorrectly flattened scales.
            x = x * torch.exp2((torch.arange(args.width)//32 % 5).float()-2)
            input_npu = x.to(torch.bfloat16).npu()
            baseline, source_scale = torch_npu.npu_dynamic_mx_quant(
                input_npu, dst_type=torch.float8_e4m3fn, block_size=32, scale_alg=0)
        else:
            input_npu = x.to(dispatch_dtype).npu()
            baseline, source_scale = input_npu, None
        payload_cpu = baseline.view(torch.uint8).cpu()
        scales_cpu = source_scale.view(torch.uint8).reshape(args.tokens, -1).cpu() if source_scale is not None else None
        source_values = dequantize(baseline.cpu(), scales_cpu, args.width)
        inventories = [None]*world
        # Test oracle only: the operator never uses this host inventory to plan.
        dist.all_gather_object(inventories, (payload_cpu, scales_cpu, routes, experts))
        input_scale = source_scale if args.prequantized else None
        actual_input = baseline if args.prequantized else input_npu
        progress(epoch, "dispatch_enter")
        received, ids, count, received_scale = ep.dispatch_with_scales(
            actual_input, routes.npu(), experts.npu(), weights.npu(),
            l1_background=background, dynamic_scale=input_scale)
        progress(epoch, "dispatch_enqueued")
        dispatch_status = ep.synchronize()
        progress(epoch, "dispatch_complete")
        dispatch_plan = ep.debug_plan()
        dispatch_metrics = ep.execution_metrics()
        assert dispatch_metrics["plan_calls"] == (0 if args.direct_only else 1)
        assert dispatch_metrics["plan_phase"] == 1
        stages = ep.schedule['dispatch_stages']
        assert dispatch_metrics["metadata_rounds"] == dispatch_metrics["payload_rounds"] == stages
        assert all(dispatch_metrics["relay_bytes"][i] == 0 for i in (0, 2, 3))
        expected = []
        for payload, scales, sr, se in inventories:
            for t in range(args.tokens):
                for k in range(args.topk):
                    if int(sr[t, k]) == rank:
                        expected.append((int(se[t, k]), *payload[t].tolist(),
                                         *(scales[t].tolist() if scales is not None else [])))
        n = int(count.cpu().item())
        received_bytes = received[:n].view(torch.uint8).cpu().tolist()
        scale_rows = received_scale[:n].reshape(n, (args.width+63)//64*2).cpu().tolist() if received_scale is not None else [[]]*n
        actual = sorted((int(e), *row, *scale) for e, row, scale in
                        zip(ids[:n].cpu().tolist(), received_bytes, scale_rows))
        assert actual == sorted(expected), "payload/scale byte mismatch or expert multiplicity mismatch"
        values = dequantize(received, received_scale, args.width)
        y = (values*(ids.float()[:, None]+1)+rank*.25).to(combine_dtype)
        progress(epoch, "combine_enter")
        output = ep.combine(y, l1_background=background)
        progress(epoch, "combine_enqueued")
        status = ep.synchronize()
        progress(epoch, "combine_complete")
        combine_metrics = ep.execution_metrics()
        combine_plan = ep.debug_plan()
        assert combine_metrics["plan_calls"] == (0 if args.direct_only else 1)
        assert combine_metrics["plan_phase"] == 2
        assert dispatch_metrics["count_rounds"] == stages and dispatch_metrics["control_rounds"] == 0
        assert dispatch_metrics["aiv_blocks"] == args.dispatch_aiv
        assert combine_metrics["aiv_blocks"] == args.combine_aiv
        assert combine_metrics["payload_rounds"] == stages
        assert combine_metrics["count_rounds"] == (stages if args.no_reuse_counts else 0)
        assert combine_metrics["control_rounds"] == (0 if args.no_reuse_counts else 1)
        assert combine_metrics["cached_phases"] == (0 if args.no_reuse_counts else stages)
        assert combine_metrics["metadata_rounds"] == (stages if args.no_reuse_counts else 1)
        assert all(combine_metrics["relay_bytes"][i] == 0 for i in (0, 1, 3))
        stride = ep.pair_epochs
        assert dispatch_status["sequence"] == epoch*stride+ep.schedule['dispatch_epochs'] and status["sequence"] == (epoch+1)*stride
        if args.direct_only:
            assert sum(dispatch_metrics["relay_bytes"]+combine_metrics["relay_bytes"]) == 0
        if args.require_no_l1:
            assert all(row["alternate_bytes"] == 0 or row["kind"] != 2 for row in dispatch_plan+combine_plan), "optional L1 was not suppressed"
        reference = reference_combine(source_values, routes, experts, weights, world, args.group_size, combine_dtype, rank)
        torch.testing.assert_close(output.cpu().float(), reference.float(),
                                   rtol=.008 if combine_dtype == torch.bfloat16 else 2e-5,
                                   atol=.015625 if combine_dtype == torch.bfloat16 else 2e-5)
        relay_total[0] += sum(dispatch_metrics["relay_flows"])
        relay_total[1] += sum(combine_metrics["relay_flows"])
        plans = [None]*world
        dist.all_gather_object(plans, (dispatch_metrics, combine_metrics))
        check_node_plans([p[0] for p in plans])
        check_node_plans([p[1] for p in plans])
        dist.barrier()
        print("HEP_ITER_PASS", json.dumps(dict(rank=rank, world=world, group_size=args.group_size,
              epoch=epoch, mode=mode, valid_experts=n, dispatch_dtype=args.dispatch_dtype,
              combine_dtype=args.combine_dtype, prequantized=args.prequantized, dispatch=dispatch_status,
              dispatch_plan=dispatch_plan, combine_plan=combine_plan, dispatch_metrics=dispatch_metrics,
              combine_metrics=combine_metrics, final=status)), flush=True)
    total = torch.tensor(relay_total, dtype=torch.int64)
    dist.all_reduce(total)
    if args.require_multipath and (total == 0).any():
        raise AssertionError("a direction selected no alternate payload; this is NOT a two-direction multipath pass")
    if args.require_no_alternate:
        assert (total == 0).all(), "expected both directions to remain direct after planning"
    ep.close()
    dist.barrier()
    if rank == 0:
        print(f"HEP_DISTRIBUTED_PASS world={world} group_size={args.group_size} dispatch={args.dispatch_dtype} combine={args.combine_dtype} alternate_flows={int(total.sum())} dispatch_alternate_flows={int(total[0])} combine_alternate_flows={int(total[1])}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
