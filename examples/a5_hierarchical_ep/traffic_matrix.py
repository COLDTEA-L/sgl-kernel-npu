"""Exact row-major record matrices and opaque payload oracle; no token routes."""
from __future__ import annotations
import json
import math
import struct
from pathlib import Path


def load_matrix_steps(path):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, list) or not data:
        raise ValueError('expected a non-empty list of flattened square matrices')
    size = None
    for i, matrix in enumerate(data):
        if not isinstance(matrix, list) or not matrix:
            raise ValueError(f'step {i}: expected a non-empty flattened matrix')
        world = int(math.sqrt(len(matrix)))
        if world < 2 or world*world != len(matrix):
            raise ValueError(f'step {i}: not a square world>=2 matrix')
        if size is not None and size != len(matrix):
            raise ValueError('world size changes across steps')
        size = len(matrix)
        if any(type(v) is not int or not 0 <= v <= 0xffffffff for v in matrix):
            raise ValueError(f'step {i}: counts must be uint32 integers, not booleans')
    return data


def step_stats(matrix, world=8):
    if len(matrix) != world*world:
        raise ValueError(f'matrix has {len(matrix)} entries; communicator world={world}')
    rows = [sum(matrix[s*world:(s+1)*world]) for s in range(world)]
    cols = [sum(matrix[s*world+d] for s in range(world)) for d in range(world)]
    diagonal = sum(matrix[s*world+s] for s in range(world))
    return dict(rows=rows, cols=cols, total=sum(rows), offdiag_total=sum(rows)-diagonal,
                diagonal=diagonal, max_edge=max((matrix[s*world+d] for s in range(world)
                for d in range(world) if s != d), default=0), empty_rows=rows.count(0))


def record_layout(dtype, width, override=None):
    if width <= 0 or dtype not in ('bf16', 'mxfp8'):
        raise ValueError('positive width and bf16/mxfp8 required')
    data = width*(2 if dtype == 'bf16' else 1)
    scales = 0 if dtype == 'bf16' else (width+63)//64*2
    stride = override if override is not None else (data+scales+63)//64*64
    if stride < 64 or stride % 64:
        raise ValueError('record bytes must be a positive multiple of 64')
    return dict(record_bytes=stride, logical_data_bytes=data, logical_scale_bytes=scales,
                width_override=override is not None, extra_header_bytes=0,
                test_tags='16 bytes overwrite payload; no quantization or arithmetic')


def build_payload(row_counts, record_bytes, tag, rank):
    # Nonzero, nonconstant tails reveal partial copies and alignment mistakes.
    record = bytes((j % 251 for j in range(record_bytes)))
    buf = bytearray(record*sum(row_counts))
    seq = 0
    for dst, count in enumerate(row_counts):
        for _ in range(count):
            struct.pack_into('<4I', buf, seq*record_bytes, tag, rank, dst, seq)
            seq += 1
    return buf


def expected_receive(matrix, world, rank, record_bytes, tag):
    # Receiver layout is source-rank order; sequence is source's packed offset.
    record = bytes((j % 251 for j in range(record_bytes)))
    total = sum(matrix[s*world+rank] for s in range(world))
    buf = bytearray(record*total)
    out = 0
    for src in range(world):
        start = sum(matrix[src*world:src*world+rank])
        for j in range(matrix[src*world+rank]):
            struct.pack_into('<4I', buf, out*record_bytes, tag, src, rank, start+j)
            out += 1
    return buf


def summarize_runs(ranks):
    import statistics
    if not ranks or any(len(r) != len(ranks[0]) for r in ranks):
        raise ValueError('inconsistent rank run counts')
    runs = []
    for n, ref in enumerate(ranks[0]):
        samples = [r[n]['samples'] for r in ranks]
        if any(len(s) != len(samples[0]) for s in samples):
            raise ValueError('inconsistent sample counts')
        for r in ranks:
            if (r[n]['step'], r[n]['policy'], r[n]['round']) != (ref['step'], ref['policy'], ref['round']):
                raise ValueError('rank run order differs')
        slowest = [[max(s[i][j] for s in samples) for j in range(2)] for i in range(len(samples[0]))]
        runs.append(dict(step=ref['step'], policy=ref['policy'], round=ref['round'],
            event_p50_us=statistics.median(s[0] for s in slowest),
            host_p50_us=statistics.median(s[1] for s in slowest), slowest_samples=slowest,
            alternate_bytes=sum(r[n]['alternate_bytes'] for r in ranks),
            planned_alternate_bytes=(sum(r[n]['planned_alternate_bytes'] for r in ranks)
                if all('planned_alternate_bytes' in r[n] for r in ranks) else None),
            traffic_scope='sum_all_ranks'))
    comparisons = []
    for step in dict.fromkeys(r['step'] for r in runs):
        d = statistics.mean(r['event_p50_us'] for r in runs if r['step']==step and r['policy']=='direct')
        m = statistics.mean(r['event_p50_us'] for r in runs if r['step']==step and r['policy']=='multipath')
        comparison = dict(step=step, direct_p50_us=d, multipath_p50_us=m,
                          reduction_pct=100*(1-m/d) if d else None)
        if any(r['step']==step and r['policy']=='plan_only' for r in runs):
            b = statistics.mean(r['event_p50_us'] for r in runs if r['step']==step and r['policy']=='plan_only')
            host = {p:statistics.mean(r['host_p50_us'] for r in runs if r['step']==step and r['policy']==p)
                    for p in ('direct','plan_only','multipath')}
            comparison.update(plan_only_p50_us=b, planner_increment_us=b-d,
                routing_increment_us=m-b, net_increment_us=m-d,
                host_planner_increment_us=host['plan_only']-host['direct'],
                host_routing_increment_us=host['multipath']-host['plan_only'],
                host_net_increment_us=host['multipath']-host['direct'])
        comparisons.append(comparison)
    return runs, comparisons
