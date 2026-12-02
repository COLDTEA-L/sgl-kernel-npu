"""Traffic-matrix driven planning + communication benchmark.

Each captured 8x8 matrix is used verbatim: rank s sends rowSum(s) records and
receives colSum(s). Nothing is packed, expanded, reduced or turned into token
routing -- the matrix IS the workload, so the operator exercises count exchange
-> Plan -> XN/CKE publish -> CCU transfer under real measured traffic shapes,
including strong skew and zero-traffic edges.

Record width is explicit: every record carries a self-describing payload
(step, source, destination, sequence). MXFP8 and BF16 differ only in the byte
width the planner sees, so this measures planning + transport, not a captured
Combine matrix.
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import struct
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

from hierarchical_ep import HierarchicalEP
from topology_config import add_die_arguments, resolve_dies
from traffic_matrix import load_matrix_steps, step_stats

DEFAULT_STEPS = Path("/home/l00934901/profiling/ep8-moe-gain-envelope/s5/steps_mooncake_k256.json")
RECORD_BYTES = {"bf16": 512, "mxfp8": 288}


def build_payload(row_counts, record_bytes, step, rank):
    """Consecutive per-destination records, each self-describing."""
    total = sum(row_counts)
    buf = bytearray(total * record_bytes)
    seq = 0
    for dst, count in enumerate(row_counts):
        for _ in range(count):
            struct.pack_into("<4I", buf, seq * record_bytes, step, rank, dst, seq)
            seq += 1
    return bytes(buf)


def verify_received(buf, col_counts, record_bytes, step, rank, world):
    """Every record this rank received must name this rank as destination."""
    total = sum(col_counts)
    if len(buf) < total * record_bytes:
        return 1, "short buffer"
    bad = 0
    seqs = set()
    for i in range(total):
        s, src, dst, seq = struct.unpack_from("<4I", buf, i * record_bytes)
        if dst != rank or s != step:
            bad += 1
        else:
            seqs.add(seq)
    return bad, "ok" if bad == 0 else "mismatched records"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", default=str(DEFAULT_STEPS))
    p.add_argument("--step", type=int, action="append")
    p.add_argument("--dtype", choices=("mxfp8", "bf16"), default="mxfp8")
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--ranks-per-node", type=int, default=8)
    p.add_argument("--max-paths", type=int, default=8)
    p.add_argument("--manifest")
    p.add_argument("--enable-l1", action="store_true")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--all-steps", action="store_true")
    p.add_argument("--output", default="logs/matrix_bench.json")
    add_die_arguments(p)
    args = p.parse_args()

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    dies = resolve_dies(args.die, args.dies, world)
    steps = load_matrix_steps(Path(args.steps))
    chosen = list(range(len(steps))) if args.all_steps else (args.step or [0, 40])
    one = RECORD_BYTES[args.dtype]

    acl = C.CDLL("libascendcl.so", mode=C.RTLD_GLOBAL)
    ptr, uint = C.c_void_p, C.c_uint32
    acl.aclrtCreateEventWithFlag.argtypes = [C.POINTER(ptr), uint]
    acl.aclrtRecordEvent.argtypes = [ptr, ptr]
    acl.aclrtEventElapsedTime.argtypes = [C.POINTER(C.c_float), ptr, ptr]

    def check(rc, what):
        if rc:
            raise RuntimeError("%s rc=%s" % (what, rc))

    events = [ptr(), ptr()]
    for e in events:
        check(acl.aclrtCreateEventWithFlag(C.byref(e), 8), "CreateEvent")

    runs = []
    for step in chosen:
        matrix = steps[step]
        stats = step_stats(matrix, world)
        row = matrix[rank * world:(rank + 1) * world]
        col = stats["cols"]
        capacity = max(sum(col), max(stats["rows"]), 1)
        payload = build_payload(row, one, step, rank)
        ep = HierarchicalEP(capacity, one, 1,
            [r // args.group_size for r in range(world)],
            [r // args.ranks_per_node for r in range(world)],
            dies=dies, max_paths=args.max_paths, enable_l1=args.enable_l1,
            manifest=args.manifest, dispatch_dtype=torch.bfloat16,
            combine_dtype=torch.bfloat16)
        buf = torch.frombuffer(bytearray(payload), dtype=torch.uint8).npu()
        rows_in = torch.tensor(row, dtype=torch.int32)
        cols_in = torch.tensor(col, dtype=torch.int32)
        for policy in ("direct", "multipath", "multipath", "direct"):
            samples = []
            stream = ep._stream()
            dist.barrier()
            for it in range(args.warmup + args.iterations):
                start = time.perf_counter_ns()
                check(acl.aclrtRecordEvent(events[0], stream), "RecordStart")
                ep._check(ep.lib.hep_matrix_transfer(ep.handle, stream,
                    rows_in.data_ptr(), cols_in.data_ptr(), one,
                    buf.data_ptr(), len(payload), 1 if policy == "direct" else 0))
                check(acl.aclrtRecordEvent(events[1], stream), "RecordEnd")
                check(acl.aclrtSynchronizeStreamWithTimeout(stream, 30000), "Sync")
                wall = (time.perf_counter_ns() - start) / 1000
                if it >= args.warmup:
                    value = C.c_float()
                    check(acl.aclrtEventElapsedTime(C.byref(value), events[0], events[1]), "Elapsed")
                    samples.append([value.value * 1000, wall])
            runs.append(dict(step=step, policy=policy, dtype=args.dtype, record_bytes=one,
                             rows=stats["rows"], cols=stats["cols"],
                             total=stats["total"], offdiag_total=stats["offdiag_total"],
                             max_edge=stats["max_edge"], capacity=capacity,
                             samples=samples))
            ep.close()
        if rank == 0:
            print("HEP_MATRIX_STEP " + json.dumps(dict(step=step, rows=stats["rows"],
                  cols=stats["cols"], total=stats["total"], record_bytes=one)), flush=True)

    gathered = [None] * world
    dist.all_gather_object(gathered, runs)
    if rank == 0:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(dict(config=vars(args), runs=gathered[0],
            ranks=world), indent=2) + "\n")
        print("HEP_MATRIX_BENCH_DONE " + json.dumps(dict(output=str(target),
              steps=len(chosen), dtype=args.dtype)), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()