"""Run full Dispatch+Combine ABBA for real calls, with strict resume and aggregation.
No matrix_bench entry is invoked. Each call has its own allocations/CCU context,
outside timing; step indices are the committed f3long archive order.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from real_moe_routes import DEFAULT_ARCHIVE, manifest, sha256

ROOT=Path(__file__).resolve().parent
SCOPE='full_dispatch_combine_prequantized_input_v1'


def build_identity(library):
    library=Path(library).resolve()
    paths=[library,library.parent/'libhep_device.so']+[ROOT/n for n in (
        'benchmark_fused.py','real_moe_routes.py','real_moe_validation.py','hierarchical_ep.py','real_moe_suite.py')]
    return {p.name:sha256(p) for p in paths}


def validate_report(report,index,signature):
    if report.get('scope')!=SCOPE or report.get('status')!='MEASURED':raise ValueError('not a completed full-MoE measurement')
    if report.get('suite_signature')!=signature:raise ValueError('resume configuration/code/library differs')
    if report['workload']['step_index']!=index:raise ValueError('wrong real call index')
    if report.get('correctness')!='payload_scales_expert_multiplicity_and_exact_weighted_combine':raise ValueError('missing real-MoE oracle')
    runs=report['runs']
    if [r['policy'] for r in runs]!=['direct','multipath','multipath','direct']:raise ValueError('incomplete ABBA')
    for run in runs:
        if len(run['ranks'])!=report['workload']['world']:raise ValueError('missing ranks')
        if any(len(r['samples'])!=report['config']['iterations'] for r in run['ranks']):raise ValueError('missing samples')


def summarize(reports,requested):
    if not reports:raise ValueError('no reports')
    indices=[r['workload']['step_index'] for r in reports]
    if len(set(indices))!=len(indices):raise ValueError('duplicate calls')
    signature=reports[0]['suite_signature']
    for r in reports:validate_report(r,r['workload']['step_index'],signature)
    result={}
    for stage in ('dispatch','combine','pair','host_pair'):
        a=sum(r['comparison'][stage]['direct_p50_us'] for r in reports)
        b=sum(r['comparison'][stage]['multipath_p50_us'] for r in reports)
        result[stage]=dict(sum_call_direct_p50_us=a,sum_call_multipath_p50_us=b,
                           latency_reduction_pct=100*(1-b/a) if a else None,
                           calls_improved=sum(r['comparison'][stage]['latency_reduction_pct']>0 for r in reports))
    return dict(scope=SCOPE,status='COMPLETE' if sorted(indices)==sorted(requested) else 'PARTIAL',
        completed_steps=indices,requested_steps=requested,comparison=result,
        total_tokens=sum(r['workload']['tokens'] for r in reports),
        calls_with_no_alternate=[r['workload']['step_index'] for r in reports
            if not any(v['alternate_flows'] for v in r['runs'] if v['policy']=='multipath')],
        note='Sum per-call ABBA P50; not end-to-end model time or average of percentage gains.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=DEFAULT_ARCHIVE)
    selection=p.add_mutually_exclusive_group()
    selection.add_argument('--steps',type=int,nargs='+',default=None)
    selection.add_argument('--all-steps',action='store_true')
    p.add_argument('--dtype',choices=('bf16','mxfp8'),required=True)
    p.add_argument('--nproc',type=int,default=8,help='local EP8; multi-node use benchmark_fused.py via torchrun directly')
    p.add_argument('--dies',default='0,0,0,0,1,1,1,1')
    p.add_argument('--width',type=int,default=5120)
    p.add_argument('--dispatch-aiv',type=int,choices=(1,2,4,8,16),default=4)
    p.add_argument('--combine-aiv',type=int,choices=(1,2,4,8,16),default=4)
    p.add_argument('--warmup',type=int,default=10)
    p.add_argument('--iterations',type=int,default=100)
    p.add_argument('--library',type=Path,default=ROOT/'build/libhierarchical_ep.so')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.nproc!=8:p.error('this launcher targets physical EP8; use distributed torchrun for multi-node EP')
    if args.width<=0 or args.width%64 or args.warmup<0 or args.iterations<1:p.error('positive width multiple64/iterations, nonnegative warmup required')
    meta=manifest(args.archive)
    indices=list(range(len(meta['groups']))) if args.all_steps else (args.steps or [0,243])
    if len(set(indices))!=len(indices) or any(i<0 or i>=len(meta['groups']) for i in indices):p.error('invalid/duplicate call index')
    config={k:v for k,v in vars(args).items() if k not in ('steps','all_steps','output_dir','resume','archive','library')}
    signature=hashlib.sha256(json.dumps(dict(config=config,archive=sha256(args.archive),build=build_identity(args.library),
        env={k:os.environ.get(k) for k in ('HEP_REFERENCE_PLANNER','HEP_COMPACT64_PLANNER','HEP_DEBUG_WAIT_POLLS',
            'HEP_PROFILE_PLAN','HCCL_OP_EXPANSION_MODE','TASK_QUEUE_ENABLE','ASCEND_LAUNCH_BLOCKING')}),sort_keys=True).encode()).hexdigest()
    args.output_dir.mkdir(parents=True,exist_ok=True);reports=[]
    for index in indices:
        out=args.output_dir/f'step_{index:04d}.json';log=out.with_suffix('.log')
        if out.exists():
            if not args.resume:raise RuntimeError(f'{out} exists; use --resume or a new output directory')
            report=json.loads(out.read_text());validate_report(report,index,signature)
        else:
            command=[sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={args.nproc}',
                str(ROOT/'benchmark_fused.py'),'--route-archive',str(args.archive.resolve()),'--route-step',str(index),
                '--dispatch-dtype',args.dtype,'--width',str(args.width),'--group-size','8','--ranks-per-node','8',
                '--dies',args.dies,'--enable-l1','--dispatch-aiv',str(args.dispatch_aiv),'--combine-aiv',str(args.combine_aiv),
                '--warmup',str(args.warmup),'--iterations',str(args.iterations),'--library',str(args.library.resolve()),'--output',str(out.resolve())]
            print(f'REAL_MOE_START step={index} call={meta["groups"][index]["call"]} log={log}',flush=True)
            with log.open('w') as stream:
                stream.write(json.dumps(dict(command=command,signature=signature))+'\n');stream.flush()
                subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
            report=json.loads(out.read_text());report['suite_signature']=signature
            validate_report(report,index,signature)
            out.write_text(json.dumps(report,indent=2)+'\n')
        reports.append(report)
        summary=summarize(reports,indices)
        (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print('REAL_MOE_PROGRESS',json.dumps(dict(step=index,completed=len(reports),total=len(indices),comparison=report['comparison'])),flush=True)
    print('REAL_MOE_SUITE_PASS',json.dumps(summary),flush=True)


if __name__=='__main__':main()
