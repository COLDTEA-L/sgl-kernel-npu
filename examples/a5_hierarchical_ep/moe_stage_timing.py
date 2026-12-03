"""Interpret instrumented MoE stages without guessing the SYS_CNT frequency."""
import argparse
import json
import math
from pathlib import Path

STAGES = (
    'prepare_primary', 'barrier_after_prepare_primary',
    'payload_primary', 'barrier_after_payload_primary',
    'endpack_primary', 'exchange_primary', 'prepare_secondary',
    'barrier_after_prepare_secondary', 'payload_secondary',
    'barrier_after_payload_secondary', 'endpack_secondary', 'exchange_secondary',
    'prepare_output', 'barrier_after_prepare_output', 'payload_output',
    'barrier_after_payload_output',
)


def decode_record(record, syscnt_hz=None):
    if len(record) != 32 or record[17] != 1:
        raise ValueError('incomplete stage trace (or old host/device ABI)')
    ticks = record[:17]
    if ticks[0] <= 0 or any(b < a for a, b in zip(ticks, ticks[1:])) or ticks[-1] == ticks[0]:
        raise ValueError('invalid/nonmonotonic SYS_CNT trace')
    intervals = dict(zip(STAGES, (b-a for a, b in zip(ticks, ticks[1:]))))
    result = dict(total_ticks=ticks[-1]-ticks[0], ticks=intervals,
                  percent_of_this_core={k:100*v/(ticks[-1]-ticks[0]) for k,v in intervals.items()})
    if syscnt_hz is not None:
        if not math.isfinite(syscnt_hz) or syscnt_hz <= 0:
            raise ValueError('verified positive SYS_CNT Hz required')
        result['us'] = {k:v*1e6/syscnt_hz for k,v in intervals.items()}
    return result


class BridgeTrace:
    """HEP adapter boundaries. Device intervals include host submission gaps.

    Read only AFTER stream completion; never add host and device durations.
    The C ABI's completion dependencies precede its following stream event,
    so *_submitted event intervals include the device work, while host intervals
    at the same boundaries measure submission itself.
    """
    NAMES = ('dispatch_enter', 'quant_enqueued', 'dispatch_producer_synced',
             'dispatch_raw_submitted', 'dispatch_raw_synced', 'count_read',
             'layout_enqueued', 'combine_enter', 'inverse_copy_enqueued',
             'combine_producer_synced', 'combine_raw_submitted')

    def __init__(self, stream):
        import torch
        self.stream = stream
        self.events = {k:torch.npu.Event(enable_timing=True) for k in self.NAMES}
        self.host = {}

    def mark(self, name):
        import time
        if name == 'dispatch_enter':
            self.host = {}
        self.events[name].record(self.stream)
        self.host[name] = time.perf_counter_ns()

    def snapshot(self):
        if set(self.host) != set(self.NAMES):
            raise ValueError('incomplete HEP adapter trace')
        return dict(device_interval_us={b:self.events[a].elapsed_time(self.events[b])*1000
                                       for a,b in zip(self.NAMES,self.NAMES[1:])},
                    host_interval_us={b:(self.host[b]-self.host[a])/1000
                                      for a,b in zip(self.NAMES,self.NAMES[1:])})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reports', type=Path, nargs='+', help='step_*.json, not summary.json')
    p.add_argument('--syscnt-hz', type=float, help='only if independently verified for this hardware')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    cases = []
    for path in args.reports:
        report = json.loads(path.read_text())
        if report.get('timing_mode') != 'diagnostic_instrumented' or report.get('status') != 'CORRECT':
            raise ValueError(f'{path}: not a stage-diagnostic report')
        for round_id, run in enumerate(report['rounds']):
            if run['backend'] == 'native':
                continue
            for rank, row in enumerate(run['ranks']):
                if len(row['stage_samples']) != report['identity']['config']['iterations']:
                    raise ValueError(f'{path}: incomplete diagnostic samples for rank {rank}')
                for sample_id, sample in enumerate(row['stage_samples']):
                    for op in ('dispatch', 'combine'):
                        cores = report['identity']['config'][op+'_aiv']
                        decoded = [decode_record(r, args.syscnt_hz) for r in sample['device'][op][:cores]]
                        # Per-core timeline only. Do NOT sum barriers over cores
                        # or sum maxima from different ranks as an operator time.
                        cases.append(dict(step=report['workload']['step_index'], rank=rank,
                            backend=run['backend'], round=round_id, sample=sample_id, operation=op,
                            cores=decoded, bridge=sample['bridge'],
                            largest_core0_interval=max(decoded[0]['ticks'],key=decoded[0]['ticks'].get)))
    if not cases:
        raise ValueError('no HEP stage samples')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(status='DIAGNOSTIC',cases=cases,
        syscnt_hz=args.syscnt_hz,note='Instrumented boundaries drain pipes. Exchange includes metadata, planner, publication and CCU wait; it is not pure link time. No cross-core/rank sums.'),indent=2)+'\n')
    from collections import Counter
    print('MOE_STAGE_DIAGNOSTIC_PASS',json.dumps(dict(records=len(cases),
          largest_core0_intervals=dict(Counter(c['operation']+':'+c['largest_core0_interval'] for c in cases)))))


if __name__ == '__main__':
    main()
