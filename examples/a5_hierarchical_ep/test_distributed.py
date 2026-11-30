"""Run with torchrun. Gloo carries startup data/test assertions, never plans."""
import argparse
from datetime import timedelta
import json
import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from hierarchical_ep import HierarchicalEP


def fixture(rank, world, tokens, width, topk, epoch, mode):
    t = torch.arange(tokens)[:, None]
    k = torch.arange(topk)[None, :]
    x = (rank*11 + t*3 + torch.arange(width)[None, :] + epoch).float() * .125
    routes = (rank*3 + t + k//2 + epoch) % world
    if mode == "hot":
        routes = torch.zeros_like(routes)
    elif mode == "local":
        routes = torch.full_like(routes, rank)
    experts = (k % 3).expand(tokens, topk).clone().int()
    weights = ((k+1).float() * .03125).expand(tokens, topk).clone()
    return x, routes.int(), experts, weights


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--ranks-per-node", type=int, default=8)
    p.add_argument("--tokens", type=int, default=4)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--topk", type=int, default=6)
    p.add_argument("--iterations", type=int, default=6)
    p.add_argument("--die", type=int, choices=(0, 1), default=0)
    p.add_argument("--enable-l1", action="store_true")
    p.add_argument("--manifest")
    p.add_argument("--max-paths", type=int, default=8)
    p.add_argument("--require-multipath", action="store_true")
    p.add_argument("--background-bytes", type=int, default=0)
    p.add_argument("--inject", choices=("invalid_rank", "capacity"))
    args = p.parse_args()
    if min(args.group_size, args.ranks_per_node, args.iterations) <= 0 or args.background_bytes < 0:
        p.error("positive group sizes/iterations and nonnegative background required")
    local = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local)
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    rank, world = dist.get_rank(), dist.get_world_size()
    ep = HierarchicalEP(args.tokens, args.width, args.topk,
                        groups=[r//args.group_size for r in range(world)],
                        nodes=[r//args.ranks_per_node for r in range(world)],
                        dies=[args.die]*world, max_paths=args.max_paths,
                        capacity=1 if args.inject == "capacity" else None,
                        enable_l1=args.enable_l1, manifest=args.manifest)
    background = torch.tensor([args.background_bytes]*2, dtype=torch.int64, device="npu")
    relay_total = 0
    if args.inject:
        data = list(fixture(rank, world, args.tokens, args.width, args.topk, 0, "spread"))
        if args.inject == "invalid_rank" and rank == 0:
            data[1][0, 0] = world
        ep.dispatch(*(v.npu() for v in data))
        caught = 0
        try:
            ep.synchronize()
        except RuntimeError as error:
            expected = 1 if args.inject == "invalid_rank" else 2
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
        mode = ("spread", "hot", "local")[epoch % 3]
        x, routes, experts, weights = fixture(rank, world, args.tokens, args.width, args.topk, epoch, mode)
        received, ids, count = ep.dispatch(*(v.npu() for v in (x, routes, experts, weights)),
                                           l1_background=background)
        dispatch_status = ep.synchronize()
        dispatch_plan = ep.debug_plan()
        expected_rows = []
        expected_ids = []
        for source in range(world):
            sx, sr, se, _ = fixture(source, world, args.tokens, args.width, args.topk, epoch, mode)
            for t in range(args.tokens):
                for k in range(args.topk):
                    if int(sr[t, k]) == rank:
                        expected_rows.append(tuple(sx[t].tolist()))
                        expected_ids.append(int(se[t, k]))
        n = int(count.cpu().item())
        actual = sorted((int(e), *row) for e, row in zip(ids[:n].cpu().tolist(), received[:n].cpu().tolist()))
        expected = sorted((e, *row) for e, row in zip(expected_ids, expected_rows))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        y = received * (ids.float()[:, None]+1) + rank*.25
        output = ep.combine(y, l1_background=background)
        status = ep.synchronize()
        reference = torch.zeros_like(x)
        for k in range(args.topk):
            reference += (x * (experts[:, k:k+1]+1) + routes[:, k:k+1]*.25) * weights[:, k:k+1]
        torch.testing.assert_close(output.cpu(), reference, rtol=2e-5, atol=2e-5)
        relay_total += status["relay_flows"]
        dist.barrier()
        print("HEP_ITER_PASS", json.dumps(dict(rank=rank, world=world, group_size=args.group_size,
              epoch=epoch, mode=mode, valid_experts=n, dispatch=dispatch_status,
              dispatch_plan=dispatch_plan, final=status)), flush=True)
    total = torch.tensor(relay_total, dtype=torch.int64)
    dist.all_reduce(total)
    if args.require_multipath and total.item() == 0:
        raise AssertionError("no alternate payload selected; this is NOT a multipath pass")
    ep.close()
    dist.barrier()
    if rank == 0:
        print(f"HEP_DISTRIBUTED_PASS world={world} group_size={args.group_size} alternate_flows={total.item()}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
