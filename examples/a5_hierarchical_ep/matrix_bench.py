"""Exact captured matrices -> CCU count exchange -> AIV Plan -> CCU payload.

No expert routing, pack, expansion or reduction. Setup/upload/oracle checks
are outside timing. Uses opaque byte records at declared BF16/MXFP8 widths,
NOT floating-point arithmetic or a captured Combine workload.
"""
from __future__ import annotations
import argparse
import ctypes as C
import hashlib
import json
import math
import os
import time
from pathlib import Path
import torch
import torch.distributed as dist
import torch_npu
from hierarchical_ep import HierarchicalEP
from topology_config import add_die_arguments, resolve_dies
from planner_checks import check_node_plans
from planner_timing import FIELDS as TIMING_FIELDS, summarize_timing, validate_sample
from traffic_matrix import (load_matrix_steps, step_stats, record_layout,
                            build_payload, expected_receive, summarize_runs)

DEFAULT_STEPS = '/home/l00934901/profiling/ep8-moe-gain-envelope/s5/steps_mooncake_k256.json'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps', default=DEFAULT_STEPS)
    p.add_argument('--step', type=int, action='append')
    p.add_argument('--all-steps', action='store_true')
    p.add_argument('--dtype', choices=('bf16', 'mxfp8'), default='mxfp8')
    p.add_argument('--width', type=int, default=5120)
    p.add_argument('--record-bytes', type=int, help='explicit aligned raw width; overrides dtype-derived stride')
    p.add_argument('--group-size', type=int, default=8)
    p.add_argument('--ranks-per-node', type=int, default=8)
    p.add_argument('--max-paths', type=int, default=8)
    p.add_argument('--manifest')
    p.add_argument('--enable-l1', action='store_true')
    p.add_argument('--planner-ablation', action='store_true', help='A/B/C/C/B/A: direct, plan-only, multipath; same transport and input')
    solver = p.add_mutually_exclusive_group()
    solver.add_argument('--reference-planner', action='store_true', help='disable compact UB L1 solver; retain generic reference planner for same-build comparisons')
    solver.add_argument('--compact64-planner', action='store_true', help='previous compact UB insertion-sort solver, for same-build comparison')
    p.add_argument('--profile-planner', action='store_true', help='diagnostic SYS_CNT boundaries with barriers/readback; NOT performance acceptance')
    p.add_argument('--timer-hz', type=float, help='optional verified SYS_CNT frequency; omit to retain raw ticks')
    p.add_argument('--register-only', action='store_true', help='create and register all three production profiles, then close; no payload execution or performance result')
    p.add_argument('--background-bytes', type=int, default=0)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--iterations', type=int, default=100)
    p.add_argument('--output', default='logs/matrix_bench.json')
    add_die_arguments(p)
    args = p.parse_args()
    if min(args.iterations, args.group_size, args.ranks_per_node, args.max_paths) <= 0 or min(args.warmup, args.background_bytes) < 0:
        p.error('positive dimensions/iterations and nonnegative warmup/background required')
    if args.timer_hz is not None and (not args.profile_planner or not math.isfinite(args.timer_hz) or args.timer_hz <= 0):
        p.error('--timer-hz requires --profile-planner and a positive verified frequency')
    if args.background_bytes >= 1 << 63:
        p.error('background budget must fit signed int64')
    try:
        steps = load_matrix_steps(args.steps)
        layout = record_layout(args.dtype, args.width, args.record_bytes)
    except ValueError as e:
        p.error(str(e))
    chosen = list(range(len(steps))) if args.all_steps else (args.step or [0])
    if len(set(chosen)) != len(chosen) or any(s < 0 or s >= len(steps) for s in chosen):
        p.error('steps must be unique valid indices')
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('gloo')
    rank, world = dist.get_rank(), dist.get_world_size()
    stats = {s:step_stats(steps[s], world) for s in chosen}
    digest = hashlib.sha256(Path(args.steps).read_bytes()).hexdigest()
    signatures = [None]*world
    dist.all_gather_object(signatures, (digest, chosen, vars(args), layout))
    # Input/output file names may differ between physical nodes, values may not.
    comparable = lambda x: (x[0], x[1], {k:v for k,v in x[2].items() if k not in ('steps','output','manifest')}, x[3])
    assert all(comparable(x)==comparable(signatures[0]) for x in signatures), 'rank benchmark configurations differ'
    dies = resolve_dies(args.die, args.dies, world)
    one = layout['record_bytes']
    capacity = max(1, max(max(v['rows']+v['cols']) for v in stats.values()))
    if capacity > 0xffffffff:
        raise ValueError('matrix row/column sum exceeds uint32 arena capacity')
    # tokens=1 is a setup placeholder, never a traffic count. Raw record width
    # fits this BF16 arena; Matrix mode overrides the production wire stride.
    os.environ['HEP_REFERENCE_PLANNER']='1' if args.reference_planner else '0'
    os.environ['HEP_COMPACT64_PLANNER']='1' if args.compact64_planner else '0'
    os.environ['HEP_PROFILE_PLAN']='1' if args.profile_planner else '0'
    ep = HierarchicalEP(1, one//2, 1,
        [r//args.group_size for r in range(world)], [r//args.ranks_per_node for r in range(world)],
        dies=dies, capacity=capacity, max_paths=args.max_paths, enable_l1=args.enable_l1,
        manifest=args.manifest, dispatch_dtype=torch.bfloat16, combine_dtype=torch.bfloat16)
    if args.register_only:
        dist.barrier()
        ep.close()
        print('HEP_REGISTER_ONLY_PASS', json.dumps(dict(rank=rank, world=world,
            capacity=capacity, payload_executed=False)), flush=True)
        dist.destroy_process_group()
        return
    acl = C.CDLL('libascendcl.so', mode=C.RTLD_GLOBAL)
    ptr = C.c_void_p
    acl.aclrtCreateEventWithFlag.argtypes = [C.POINTER(ptr), C.c_uint32]
    acl.aclrtRecordEvent.argtypes = [ptr, ptr]
    acl.aclrtDestroyEvent.argtypes = [ptr]
    acl.aclrtEventElapsedTime.argtypes = [C.POINTER(C.c_float), ptr, ptr]
    acl.aclrtSynchronizeStreamWithTimeout.argtypes = [ptr, C.c_int32]
    def check(rc):
        if rc: raise RuntimeError(f'ACL matrix benchmark rc={rc}')
    events = [ptr(), ptr()]
    for e in events: check(acl.aclrtCreateEventWithFlag(C.byref(e), 8))
    policies = ('direct','plan_only','multipath','multipath','plan_only','direct') if args.planner_ablation else ('direct','multipath','multipath','direct')
    modes = {'multipath':0, 'direct':1, 'plan_only':2}
    runs, sequence = [], 0
    for step in chosen:
        matrix, st = steps[step], stats[step]
        row = (C.c_uint32*world)(*matrix[rank*world:(rank+1)*world])
        background = (C.c_uint64*2)(args.background_bytes, args.background_bytes)
        for round_id, policy in enumerate(policies):
            tag = step*len(policies)+round_id+1  # changes per ABBA run; stale data cannot pass
            raw = build_payload(list(row), one, tag, rank)
            expected = expected_receive(matrix, world, rank, one, tag)
            host_result = (C.c_ubyte*max(1,len(expected)))()
            # torch.frombuffer does not support an empty buffer.
            payload = torch.frombuffer(raw, dtype=torch.uint8).npu() if raw else torch.empty(1, dtype=torch.uint8, device='npu')
            stream = ep._stream()
            ep._check(ep.lib.hep_matrix_prepare(ep.handle, stream, row, one,
                payload.data_ptr(), len(raw), background))
            def verify():
                state = ep.synchronize()
                assert state['sequence']==sequence and state['received']==st['cols'][rank], state
                assert state['packed']==st['rows'][rank], state
                ep._check(ep.lib.hep_matrix_read(ep.handle, host_result, len(expected)))
                assert C.string_at(host_result, len(expected))==expected, f'payload mismatch rank={rank} step={step} round={round_id}'
                return state
            print('HEP_MATRIX_PROGRESS', json.dumps(dict(rank=rank, step=step, round=round_id, policy=policy, stage='validation_enter')), flush=True)
            ep._check(ep.lib.hep_matrix_run_mode(ep.handle, stream, modes[policy]))
            sequence += 2
            verify()  # mandatory preflight, even warmup=0
            samples, timing_samples = [], []
            dist.barrier()
            for it in range(args.warmup+args.iterations):
                started = time.perf_counter_ns()
                check(acl.aclrtRecordEvent(events[0], stream))
                ep._check(ep.lib.hep_matrix_run_mode(ep.handle, stream, modes[policy]))
                sequence += 2
                check(acl.aclrtRecordEvent(events[1], stream))
                # Uses production timeout snapshots when HEP_DEBUG_WAIT_POLLS is set.
                check(acl.aclrtSynchronizeStreamWithTimeout(stream, 30000))
                wall = (time.perf_counter_ns()-started)/1000
                if it>=args.warmup:
                    ms = C.c_float()
                    check(acl.aclrtEventElapsedTime(C.byref(ms), events[0], events[1]))
                    samples.append([ms.value*1000, wall])
                    if args.profile_planner:
                        timing = validate_sample(ep.plan_timing())
                        assert timing[8]==1, ('expected Matrix DispatchExpand timing', timing)
                        if policy=='direct': assert timing[7]==0, timing
                        elif args.reference_planner: assert timing[7]==1, timing
                        elif args.compact64_planner: assert timing[7] in (1, 2), timing
                        timing_samples.append(timing)
            state = verify()
            metrics, plan = ep.execution_metrics(), ep.debug_plan()
            assert metrics['count_rounds']==metrics['metadata_rounds']==metrics['payload_rounds']==1, metrics
            assert metrics['plan_calls']==int(policy!='direct'), metrics
            plans = [None]*world
            dist.all_gather_object(plans, metrics)
            check_node_plans(plans)
            assert sum(x['direct_bytes']+x['alternate_bytes'] for x in plan)==len(raw)
            if policy in ('direct','plan_only'): assert sum(x['alternate_bytes'] for x in plan)==0
            if policy!='plan_only': assert sum(x['alternate_bytes'] for x in plan)==sum(metrics['relay_bytes'])
            # Metrics always describe the evaluated candidate; debug plan is
            # read back from device and describes the XN commands published.
            if policy!='direct':
                signature=tuple(metrics[k] for k in ('model_peak_before','model_peak_after','half_split_peak','selected_policy','node_alternate_flows'))+(tuple(metrics['relay_bytes']),tuple(metrics['relay_flows']))
                if round_id==1: candidate_signature=signature
                else: assert signature==candidate_signature, 'B/C candidate changed on identical counts/topology/budget'
            runs.append(dict(step=step, round=round_id, policy=policy, samples=samples, stats=st,
                metrics=metrics, plan=plan, state=state,
                plan_timing_samples=timing_samples,
                plan_timing_summary=summarize_timing(timing_samples,args.timer_hz) if timing_samples else None,
                validation='full_bytes_pass',
                metrics_scope='planner_candidate', plan_scope='published_commands',
                planned_alternate_bytes=sum(metrics['relay_bytes']),
                payload_policy='direct' if policy=='plan_only' else policy,
                direct_bytes=sum(x['direct_bytes'] for x in plan),
                alternate_bytes=sum(x['alternate_bytes'] for x in plan)))
            print('HEP_MATRIX_RUN_PASS', json.dumps(dict(rank=rank, step=step, round=round_id, policy=policy,
                sequence=sequence, received=state['received'], plan=metrics,
                planned_alternate_bytes=sum(metrics['relay_bytes']), published_alternate_bytes=sum(x['alternate_bytes'] for x in plan))), flush=True)
            dist.barrier()
    gathered = [None]*world
    dist.all_gather_object(gathered, runs)
    ep.close()  # exactly once, after ALL ABBA rounds and steps
    for e in events: check(acl.aclrtDestroyEvent(e))
    if rank==0:
        aggregate, comparisons = summarize_runs(gathered)
        target = Path(args.output); target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(dict(config=vars(args), source_sha256=digest, layout=layout,
            capacity=capacity, runs=aggregate, comparisons=comparisons, rank_runs=gathered,
            status='DIAGNOSTIC' if args.profile_planner else 'MEASURED',
            plan_timing_fields=TIMING_FIELDS if args.profile_planner else None, scope='count exchange + planner + raw payload; not full MoE'), indent=2)+'\n')
        print('HEP_MATRIX_BENCH_DONE', json.dumps(dict(output=str(target), comparisons=comparisons)), flush=True)
    dist.barrier();dist.destroy_process_group()

if __name__=='__main__': main()
