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
EXCHANGE_STAGES = ('prepare_control','metadata_exchange','plan',
                   'command_publish','payload_wait','completion')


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
    details={}
    for phase,name in enumerate(('primary','secondary')):
        points=record[18+phase*7:25+phase*7]
        if not any(points):continue  # old reports / non-controller cores
        outer=5 if phase==0 else 11
        if min(points)<=0 or any(b<a for a,b in zip(points,points[1:])) or not(ticks[outer]<=points[0]<=points[-1]<=ticks[outer+1]):
            raise ValueError('invalid exchange substage trace')
        parts=dict(zip(EXCHANGE_STAGES,(b-a for a,b in zip(points,points[1:]))))
        detail=dict(total_ticks=points[-1]-points[0],ticks=parts,
                    outer_interval_ticks=intervals['exchange_'+name],controller_core=0)
        if syscnt_hz is not None:detail['us']={k:v*1e6/syscnt_hz for k,v in parts.items()}
        details[name]=detail
    if details:result['exchange_details']=details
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


class NativeBridgeTrace(BridgeTrace):
    NAMES=('dispatch_enter','dispatch_prepared','dispatch_post_begin','dispatch_done',
           'combine_enter','combine_prepared','combine_post_begin','combine_done')

    def snapshot(self):
        result=super().snapshot()
        result['scope']={
            'dispatch_prepared':'upstream counts and first permutation',
            'dispatch_post_begin':'upstream quantization (if enabled), scale/payload AllToAllV, host enqueue/wait/free',
            'dispatch_done':'upstream expert permutation',
            'combine_enter':'gap between dispatch and combine, not a communication stage',
            'combine_prepared':'upstream expert inverse permutation',
            'combine_post_begin':'upstream BF16 AllToAllV, host enqueue/wait/free',
            'combine_done':'upstream token inverse permutation and weighting',
        }
        result['pure_link_time']=False
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reports', type=Path, nargs='+', help='step_*.json, not summary.json')
    p.add_argument('--syscnt-hz', type=float, help='only if independently verified for this hardware')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    cases = [];native_cases=[]
    for path in args.reports:
        report = json.loads(path.read_text())
        if report.get('timing_mode') != 'diagnostic_instrumented' or report.get('status') != 'CORRECT':
            raise ValueError(f'{path}: not a stage-diagnostic report')
        for round_id, run in enumerate(report['rounds']):
            if run['backend'] == 'native':
                for rank,row in enumerate(run['ranks']):
                    samples=row.get('stage_samples',[])
                    if not samples:continue  # old diagnostic reports had no native hooks
                    if len(samples)!=report['identity']['config']['iterations']:
                        raise ValueError(f'{path}: incomplete native samples for rank {rank}')
                    for sample_id,sample in enumerate(samples):
                        native_cases.append(dict(step=report['workload']['step_index'],rank=rank,round=round_id,
                            sample=sample_id,bridge=sample['native_bridge']))
                continue
            for rank, row in enumerate(run['ranks']):
                if len(row['stage_samples']) != report['identity']['config']['iterations']:
                    raise ValueError(f'{path}: incomplete diagnostic samples for rank {rank}')
                for sample_id, sample in enumerate(row['stage_samples']):
                    for op in ('dispatch', 'combine'):
                        cores = report['identity']['config'][op+'_aiv']
                        decoded = [decode_record(r, args.syscnt_hz) for r in sample['device'][op][:cores]]
                        schedule=report.get('schedule',{})
                        if schedule.get('single_group'):
                            expected={'secondary'} if op=='dispatch' else {'primary'}
                            if set(decoded[0].get('exchange_details',{}))!=expected:
                                raise ValueError('single-group trace must contain exactly its active exchange')
                        # Per-core timeline only. Do NOT sum barriers over cores
                        # or sum maxima from different ranks as an operator time.
                        cases.append(dict(step=report['workload']['step_index'], rank=rank,
                            backend=run['backend'], round=round_id, sample=sample_id, operation=op,
                            cores=decoded, bridge=sample['bridge'],schedule=schedule,
                            largest_core0_interval=max(decoded[0]['ticks'],key=decoded[0]['ticks'].get)))
    if not cases:
        raise ValueError('no HEP stage samples')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(status='DIAGNOSTIC',cases=cases,native_cases=native_cases,
        syscnt_hz=args.syscnt_hz,note='Instrumented boundaries drain pipes. Exchange includes metadata, planner, publication and CCU wait; non-controller exchange includes the collective barrier. Native dispatch transport interval includes quantization. Neither is pure link time. No cross-core/rank sums.'),indent=2)+'\n')
    from collections import Counter
    print('MOE_STAGE_DIAGNOSTIC_PASS',json.dumps(dict(records=len(cases),native_records=len(native_cases),
          largest_core0_intervals=dict(Counter(c['operation']+':'+c['largest_core0_interval'] for c in cases)))))


if __name__ == '__main__':
    main()
