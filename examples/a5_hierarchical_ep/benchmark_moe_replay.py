"""Persistent, semantically matched native-vLLM / HEP direct / HEP multipath replay.

BF16 input + real top-k -> expert layout (BF16 or MXFP8+scales) -> weighted BF16
output. Includes quantization, sort/inverse-sort and API bridge costs; excludes
router, expert GEMM, initialization and untimed correctness checks.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

from real_moe_routes import DEFAULT_ARCHIVE, manifest, load_step, sha256
from vllm_replay_contract import SCOPE, ORDER, decisions, selector_from_source, step_counts, summarize, check_native_source
from moe_baseline_report import row_hashes, slowest_timings
from topology_config import resolve_dies
from native_replay_runtime import native_replay_runtime

ROOT=Path(__file__).resolve().parent


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def collective_probe(output,columns,expected,absolute_sum,context,output_dir,dist):
    """Collect all ranks' probe outcomes before any rank starts timed work.

    A local numerical failure must not be hidden by seven secondary Gloo errors.
    This is outside operator timing and does not change the acceptance bound.
    """
    from replay_numeric import check_probe
    result=None;failure=None
    try:result=check_probe(output,columns,expected,absolute_sum)
    except Exception as error:
        failure=dict(context,error=str(error),details=getattr(error,'details',None))
        write_json(output_dir/f'failure_step_{context["step"]:04d}_round_{context["round"]}_rank_{context["rank"]}.json',failure)
        print('MOE_REPLAY_PROBE_FAIL '+json.dumps(failure,sort_keys=True),flush=True)
    failures=[None]*dist.get_world_size();dist.all_gather_object(failures,failure)
    failures=[item for item in failures if item is not None]
    if failures:
        if dist.get_rank()==0:
            write_json(output_dir/'failure.json',dict(status='FAILED',stage='combine_probe',failures=failures,
                note='step_*.json CORRECT applies only to completed calls; this run did not pass'))
        raise RuntimeError('MOE_REPLAY_PROBE_FAILED '+json.dumps(dict(step=context['step'],round=context['round'],
            backend=context['backend'],failed_ranks=[item['rank'] for item in failures]),sort_keys=True))
    return result


class HepReplay:
    def __init__(self,ep,args,dtype,device_op):
        import torch
        self.ep=ep;self.args=args;self.dtype=dtype;self.device_op=device_op
        self.stream=torch.npu.current_stream();self.quant=args.dtype=='mxfp8'
        self.trace=None
        if args.diagnose_stages:
            from moe_stage_timing import BridgeTrace
            self.trace=BridgeTrace(self.stream)
        self.raw=torch.empty((ep.capacity,args.width),dtype=torch.uint8 if self.quant else torch.bfloat16,device='npu')
        self.ids=torch.empty(ep.capacity,dtype=torch.int32,device='npu')
        self.count=torch.empty(1,dtype=torch.int64,device='npu')
        self.scales=torch.empty((ep.capacity,args.width//32),dtype=torch.uint8,device='npu') if self.quant else None
        self.expert=torch.empty((ep.capacity,args.width),dtype=torch.bfloat16,device='npu')
        self.output=torch.empty((ep.token_bound,args.width),dtype=torch.bfloat16,device='npu')

    def bind(self,x,routes,experts,weights,direct):
        self.ep.prepare_iteration(x.shape[0],direct_only=direct)
        self.x=x;self.routes=routes;self.experts=experts;self.weights=weights
        self.final=self.output[:x.shape[0]]

    def quantize(self,x):
        import torch
        if not self.quant:return x,None
        if not x.shape[0]:
            return torch.empty((0,self.args.width),dtype=torch.uint8,device=x.device).view(self.dtype),torch.empty((0,self.args.width//32),dtype=torch.uint8,device=x.device)
        return self.device_op.DeviceOperator.npu_dynamic_quant(x,act_quant_type=self.dtype,use_mxfp_quant=True)

    def dispatch(self):
        import torch
        if self.trace:self.trace.mark('dispatch_enter')
        data,scales=self.quantize(self.x)
        if self.trace:self.trace.mark('quant_enqueued')
        self.stream.synchronize()  # torch_npu producer queue -> external C API
        if self.trace:self.trace.mark('dispatch_producer_synced')
        self.ep._check(self.ep.lib.hep_dispatch_v2(self.ep.handle,self.stream.npu_stream,data.data_ptr(),
            self.routes.data_ptr(),self.experts.data_ptr(),self.weights.data_ptr(),0,self.raw.data_ptr(),
            self.ids.data_ptr(),self.count.data_ptr(),scales.data_ptr() if scales is not None else 0,
            self.scales.data_ptr() if self.scales is not None else 0))
        if self.trace:self.trace.mark('dispatch_raw_submitted')
        self.stream.synchronize()
        if self.trace:self.trace.mark('dispatch_raw_synced')
        n=int(self.count.item())
        if self.trace:self.trace.mark('count_read')
        if not 0<=n<=self.ep.capacity:raise RuntimeError('invalid HEP expert count')
        ids=self.ids[:n];order=torch.argsort(ids,stable=True).long();inverse=torch.argsort(order).long()
        payload=self.raw[:n].index_select(0,order)
        if self.quant:payload=payload.view(self.dtype)
        scale=self.scales[:n].index_select(0,order) if self.scales is not None else None
        counts=torch.histc(ids,bins=384//self.ep.world,min=0,max=384//self.ep.world).to(torch.int64)
        if self.trace:self.trace.mark('layout_enqueued')
        return payload,scale,counts,(inverse,n)

    def combine(self,y,metadata):
        if self.trace:self.trace.mark('combine_enter')
        inverse,n=metadata
        self.expert[:n].copy_(y.index_select(0,inverse))
        if self.trace:self.trace.mark('inverse_copy_enqueued')
        self.stream.synchronize()
        if self.trace:self.trace.mark('combine_producer_synced')
        self.ep._check(self.ep.lib.hep_combine(self.ep.handle,self.stream.npu_stream,self.expert.data_ptr(),0,0,self.final.data_ptr()))
        if self.trace:self.trace.mark('combine_raw_submitted')
        return self.final


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=DEFAULT_ARCHIVE)
    selection=p.add_mutually_exclusive_group()
    selection.add_argument('--steps',type=int,nargs='+')
    selection.add_argument('--all-steps',action='store_true')
    p.add_argument('--dtype',choices=('bf16','mxfp8'),required=True)
    p.add_argument('--width',type=int,default=5120)
    p.add_argument('--native-quant-type',choices=('W4A8MXFP','W8A8MXFP'),default='W4A8MXFP',help='DS original W4A8 MXFP MoE profile; no expert weights/GEMM are loaded')
    p.add_argument('--dies',default='0,0,0,0,1,1,1,1')
    p.add_argument('--mc2-capacity',type=int,help='actual TP1 model capacity; unnecessary if every call exceeds upstream limit')
    p.add_argument('--dispatch-aiv',type=int,choices=(1,2,4,8,16),default=4)
    p.add_argument('--combine-aiv',type=int,choices=(1,2,4,8,16),default=4)
    p.add_argument('--expect-single-group',type=int,choices=(0,1),help='assert the runtime-selected transport schedule')
    p.add_argument('--iterations',type=int,default=100)
    p.add_argument('--warmup',type=int,default=10)
    p.add_argument('--library',type=Path,default=ROOT/'build_vector/libhierarchical_ep.so')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--integrated-ccu',action='store_true',help='exercise model-facing CCU dispatcher with native single-node processing')
    p.add_argument('--nodes',help='physical node label for every EP rank; required with --integrated-ccu')
    p.add_argument('--diagnose-stages',action='store_true',help='instrument AIV stages and HEP adapter; diagnostic only, not performance results')
    args=p.parse_args()
    if args.integrated_ccu and args.diagnose_stages:p.error('integrated replay is uninstrumented; use profiler for this path')
    if args.integrated_ccu and os.environ.get('TASK_QUEUE_ENABLE')!='0':p.error('start all three backends with TASK_QUEUE_ENABLE=0')
    if args.diagnose_stages:os.environ['HEP_PROFILE_STAGES']='1'
    elif os.environ.get('HEP_PROFILE_STAGES')=='1':p.error('use --diagnose-stages to label instrumented results')
    if args.width<64 or args.width%64 or args.iterations<1 or args.warmup<0:p.error('width multiple64, positive iterations and nonnegative warmup required')
    startup=time.perf_counter()
    import torch
    import torch.distributed as dist
    import torch_npu
    torch.npu.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('gloo')
    rank,world=dist.get_rank(),dist.get_world_size();args.dies=resolve_dies(None,args.dies,world)
    if world not in (8,16,32,64):raise ValueError('real source mapping supports EP8/16/32/64')
    meta=manifest(args.archive)
    if meta['placement64']!=[e//6 for e in range(384)]:raise ValueError('native replay contract requires contiguous simulator placement, no EPLB')
    indices=list(range(len(meta['groups']))) if args.all_steps else (args.steps or [0,243])
    if len(indices)!=len(set(indices)) or any(i<0 or i>=len(meta['groups']) for i in indices):raise ValueError('invalid call indices')
    with native_replay_runtime() as runtime_config:
        print('MOE_REPLAY_NATIVE_CONFIG '+json.dumps(dict(rank=rank,**runtime_config),sort_keys=True),flush=True)
        from vllm_ascend.ops.fused_moe import token_dispatcher as native
        from vllm_ascend import ascend_forward_context as forward
        from vllm_ascend.ops.fused_moe import moe_utils
        from vllm_ascend.ops.fused_moe.dataclass import moe_quant
        from vllm_ascend.quantization import utils as quant_utils
        from vllm_ascend.device import device_op
        from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams,MoEMxfpParams
        from vllm_ascend.quantization.quant_type import QuantType
        from hierarchical_ep import HierarchicalEP
        from native_replay_adapter import make_native,NativeReplay
        from real_moe_validation import expected_combine,check_combine
        from replay_numeric import expected_probe,probe_values
        native_root=Path(inspect.getfile(native)).resolve().parents[3]
        native_contract=check_native_source(native_root)
        choose,selector=selector_from_source(native_root)
        selected=decisions(meta,indices,world,choose,selector['mc2_rank_limit'],args.mc2_capacity)
        cfg=SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace(num_experts_per_tok=6)),parallel_config=SimpleNamespace(world_size_across_dp=world))
        for row in selected:
            actual=forward._select_capacity_and_world_size_moe_comm_method(row['max_tokens'],cfg,args.mc2_capacity or selector['mc2_rank_limit']).name
            if actual!=row['native']:raise RuntimeError('imported native selector disagrees with source audit')
        files=[Path(inspect.getfile(module)) for module in (native,forward,device_op,moe_utils,moe_quant,quant_utils)]
        files += [ROOT/name for name in ('benchmark_moe_replay.py','native_replay_adapter.py','vllm_replay_contract.py',
                  'real_moe_routes.py','real_moe_validation.py','moe_baseline_report.py','hierarchical_ep.py','replay_numeric.py',
                  'native_replay_runtime.py','moe_stage_timing.py')]
        if args.integrated_ccu:
            files += [ROOT/'integrated_replay_adapter.py']
            files += [native_root/'vllm_ascend/ops/fused_moe'/name for name in ('ccu_dispatcher.py','ccu_config.py','ccu_transport.py')]
        files += [args.library,args.library.parent/'libhep_device.so']
        source={str(path.name):sha256(path) for path in files}
        config={k:v for k,v in vars(args).items() if k not in ('steps','all_steps','output_dir','resume','archive','library')}
        env={k:os.environ.get(k) for k in ('HCCL_OP_EXPANSION_MODE','HCCL_ALGO','HCCL_BUFFSIZE','TASK_QUEUE_ENABLE',
            'ASCEND_LAUNCH_BLOCKING','HEP_REFERENCE_PLANNER','HEP_COMPACT64_PLANNER','HEP_PROFILE_PLAN','HEP_PROFILE_STAGES','HEP_REFERENCE_METADATA','HEP_SINGLE_GROUP','HEP_DEBUG_WAIT_POLLS')}
        identity=dict(config=config,world=world,archive_sha256=sha256(args.archive),source=source,
                      torch=torch.__version__,torch_npu=torch_npu.__version__,environment=env,scope=SCOPE,
                      native_contract=native_contract,native_runtime_config=runtime_config)
        signature=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        all_ids=[None]*world;dist.all_gather_object(all_ids,signature)
        if any(v!=signature for v in all_ids):raise RuntimeError('rank code/config/library/data mismatch')
        selector.pop('path',None)
        args.output_dir.mkdir(parents=True,exist_ok=True)
        reports=[];pending=[]
        if rank==0:
            for row in selected:
                out=args.output_dir/f'step_{row["index"]:04d}.json'
                if out.exists():
                    if not args.resume:raise RuntimeError(f'{out} exists; use --resume or new directory')
                    report=json.loads(out.read_text())
                    if report['signature']!=signature or report['selection']!=row:raise RuntimeError('resume signature/selection mismatch')
                    summarize([report],[row['index']]);reports.append(report)
                else:pending.append(row)
            write_json(args.output_dir/'selection.json',dict(selector=selector,calls=selected,signature=signature,identity=identity))
        box=[pending];dist.broadcast_object_list(box,src=0);pending=box[0]
        if not pending:
            if rank==0:write_json(args.output_dir/'summary.json',summarize(reports,indices))
            dist.destroy_process_group();return
        # Bound all calls, not just this invocation's subset, for reproducible resume.
        token_bound=max(1,max(max(step_counts(g,world)) for g in meta['groups']))
        # Proven conservative bound for every phase (including remote primary
        # fanout). Reserve once; actual records/tokens are never padded to it.
        capacity=max(1,max(g['tokens']*6 for g in meta['groups']))
        dtype=torch.float8_e4m3fn if args.dtype=='mxfp8' else torch.bfloat16
        quant=MoEQuantParams(quant_type=getattr(QuantType,args.native_quant_type),mxfp=MoEMxfpParams(act_quant_type=dtype,use_bf16=True)) if args.dtype=='mxfp8' else MoEQuantParams()
        hccl=dist.new_group(backend='hccl')
        native_trace=None
        if args.diagnose_stages:
            if any(row['native']!='ALLTOALL' for row in pending):
                raise RuntimeError('native stage boundary diagnostic supports ALLTOALL only; use uninstrumented replay for MC2')
            from moe_stage_timing import NativeBridgeTrace
            native_trace=NativeBridgeTrace(torch.npu.current_stream())
        all_class,mc_class=make_native(native,hccl,args.mc2_capacity,world,rank,native_trace)
        dispatchers={method:(all_class(top_k=6,num_experts=384,num_local_experts=384//world) if method=='ALLTOALL' else mc_class())
                     for method in sorted({row['native'] for row in pending})}
        if args.integrated_ccu:
            from integrated_replay_adapter import IntegratedReplay
            hep=IntegratedReplay(args,hccl,dist.group.WORLD,world,rank,token_bound,capacity,quant)
            ep=hep
        else:
            ep=HierarchicalEP(token_bound,args.width,6,groups=[r//8 for r in range(world)],nodes=[r//8 for r in range(world)],
                dies=args.dies,capacity=capacity,library=str(args.library.resolve()),enable_l1=True,
                dispatch_dtype=dtype,combine_dtype=torch.bfloat16,dispatch_aiv=args.dispatch_aiv,combine_aiv=args.combine_aiv)
            hep=HepReplay(ep,args,dtype,device_op)
        if args.expect_single_group is not None and ep.schedule['single_group']!=args.expect_single_group:
            raise RuntimeError(f'unexpected execution schedule: {ep.schedule}')
        stream=torch.npu.current_stream()
        probe_columns=torch.linspace(0,args.width-1,33).long().unique()
        torch.npu.synchronize();dist.barrier()
        init_seconds=time.perf_counter()-startup
        init_all=[None]*world;dist.all_gather_object(init_all,init_seconds)
        if rank==0:
            write_json(args.output_dir/'initialization.json',dict(seconds_by_rank=init_all,context_creations_per_rank=1,
                ccu_profiles_per_rank=hep.profiles if args.integrated_ccu else 3,token_bound=token_bound,record_capacity=capacity,signature=signature,schedule=ep.schedule))
            print('MOE_REPLAY_INITIALIZED',json.dumps(dict(seconds=max(init_all),contexts_per_rank=1,calls=len(pending))),flush=True)
        expected_sequence=0
        events=[torch.npu.Event(enable_timing=True) for _ in range(3)]
        for selection in pending:
            case_started=time.perf_counter();index=selection['index'];prep=time.perf_counter()
            replay=load_step(args.archive,index,world,8)
            if replay['capacity']>capacity or replay['token_bound']>token_bound:raise RuntimeError('registered bounds insufficient')
            nlocal=replay['local_tokens'][rank]
            # Synthetic activations/weights, exact real top-k and token counts.
            t=torch.arange(nlocal)[:,None];x_cpu=((t*3+torch.arange(args.width)[None,:]+rank*11)%128).float()*.125
            # Five hexadecimal digits remain exact under this row's MX scaling;
            # uniqueness is checked after quantization below.
            tag=rank*token_bound+torch.arange(nlocal)
            for digit in range(5):x_cpu[:,digit]=(tag//(16**digit)%16).float()*.125
            weights_cpu=(torch.arange(1,7).float()/32)[None,:].expand(nlocal,6).clone()
            x=x_cpu.to(torch.bfloat16).npu();weights=weights_cpu.npu()
            routes=torch.tensor(replay['routes'][rank],dtype=torch.int32).reshape(nlocal,6).npu()
            experts=torch.tensor(replay['experts'][rank],dtype=torch.int32).reshape(nlocal,6).npu()
            logical=torch.tensor(replay['logical_experts'][rank],dtype=torch.int32).reshape(nlocal,6).npu()
            # Outside timing: independent source-byte/scale multiset oracle.
            oracle,scale=hep.quantize(x)
            hashes=row_hashes(oracle.view(torch.uint8).cpu().numpy(),scale.view(torch.uint8).reshape(nlocal,args.width//32).cpu().numpy() if scale is not None else None)
            inventories=[None]*world;dist.all_gather_object(inventories,hashes)
            from collections import Counter
            hash_sources={h:src*token_bound+tok for src,rows in enumerate(inventories) for tok,h in enumerate(rows)}
            if len(hash_sources)!=sum(map(len,inventories)):raise RuntimeError('oracle activation tags collide after quantization')
            expected_records=Counter((replay['experts'][src][tok][k],inventories[src][tok])
                for src,rows in enumerate(replay['routes']) for tok,dests in enumerate(rows) for k,dst in enumerate(dests) if dst==rank)
            expected=expected_combine(replay,rank,world,weights_cpu)
            probe_expected,probe_abs_sum=expected_probe(replay,rank,token_bound,probe_columns,weights_cpu)
            native_case=NativeReplay(selection['native'],dispatchers[selection['native']],quant,world,rank)
            native_case.bind(x,logical,weights,selection['max_tokens'])
            torch.npu.synchronize();prepare_seconds=time.perf_counter()-prep
            def check_dispatch(result,make_output=True):
                payload,scales,counts,metadata=result
                numbers=[int(v) for v in counts.cpu().tolist()]
                if len(numbers)!=384//world or any(v<0 for v in numbers):raise RuntimeError('invalid expert counts')
                n=sum(numbers)
                if payload.dtype!=dtype or payload.shape[1]!=args.width or n>payload.shape[0]:raise RuntimeError('native/HEP output contract mismatch')
                ids=[e for e,num in enumerate(numbers) for _ in range(num)]
                if args.dtype=='mxfp8' and scales is None:raise RuntimeError('missing MX scales')
                actual=row_hashes(payload[:n].view(torch.uint8).cpu().numpy(),
                    scales[:n].view(torch.uint8).reshape(n,args.width//32).cpu().numpy() if scales is not None else None)
                if Counter(zip(ids,actual))!=expected_records:raise RuntimeError('dispatch payload/scales/expert multiplicity mismatch')
                row_ids=(torch.tensor([rank*(384//world)+e for e in ids],dtype=torch.int64),
                         torch.tensor([hash_sources[h] for h in actual],dtype=torch.int64))
                if not make_output:return row_ids
                values=torch.zeros(payload.shape[0],dtype=torch.bfloat16)
                values[:n]=torch.tensor([((rank*(384//world)+e)%7+1)*.125 for e in ids],dtype=torch.bfloat16)
                return values[:,None].expand(-1,args.width).contiguous().npu(),row_ids
            rounds=[];oracle_seconds=0.;measured_loop_seconds=0.;rebind_seconds=0.
            for round_index,backend in enumerate(ORDER):
                round_context=dict(rank=rank,step=index,call=selection['call'],round=round_index,backend=backend,
                    dtype=args.dtype,sequence_before=expected_sequence,requested_steps=indices,signature=signature)
                print('MOE_REPLAY_ROUND_BEGIN '+json.dumps(round_context,sort_keys=True),flush=True)
                provider=native_case if backend=='native' else hep
                rebind_start=time.perf_counter()
                if backend!='native':hep.bind(x,routes,experts,weights,backend=='direct')
                rebind_seconds+=time.perf_counter()-rebind_start
                check_start=time.perf_counter()
                result=provider.dispatch();torch.npu.synchronize()
                expert_output,_=check_dispatch(result);torch.npu.synchronize()
                if backend=='native':native_case.validate_combine_contract(expert_output,result[3])
                output=provider.combine(expert_output,result[3]);torch.npu.synchronize();check_combine(output,expected)
                if expert_output.untyped_storage().nbytes()!=expert_output.numel()*expert_output.element_size():raise RuntimeError('native consumed reusable expert output storage')
                del result,output
                probe=provider.dispatch();torch.npu.synchronize()
                probe_experts,probe_sources=check_dispatch(probe,False)
                probe_y=torch.zeros(probe[0].shape,dtype=torch.bfloat16,device=x.device)
                probe_columns_values=torch.zeros((probe_y.shape[0],len(probe_columns)),dtype=torch.bfloat16)
                probe_columns_values[:len(probe_experts)]=probe_values(probe_sources,probe_experts,probe_columns)
                probe_y.index_copy_(1,probe_columns.to(x.device),probe_columns_values.npu())
                torch.npu.synchronize()
                probe_out=provider.combine(probe_y,probe[3]);torch.npu.synchronize()
                numeric_error=collective_probe(probe_out,probe_columns,probe_expected,probe_abs_sum,
                    round_context,args.output_dir,dist)
                del probe,probe_y,probe_out,probe_experts,probe_sources,probe_columns_values
                if backend!='native':
                    expected_sequence+=2*ep.pair_epochs
                    if ep.synchronize()['sequence']!=expected_sequence:raise RuntimeError('sequence changed across reused contexts')
                oracle_seconds+=time.perf_counter()-check_start
                samples=[];stage_samples=[];dist.barrier();loop_start=time.perf_counter()
                for iteration in range(args.warmup+args.iterations):
                    torch.npu.synchronize();began=time.perf_counter_ns()
                    events[0].record(stream);result=provider.dispatch();events[1].record(stream)
                    output=provider.combine(expert_output,result[3]);events[2].record(stream)
                    torch.npu.synchronize();wall=(time.perf_counter_ns()-began)/1000
                    if iteration>=args.warmup:samples.append([events[0].elapsed_time(events[1])*1000,
                        events[1].elapsed_time(events[2])*1000,events[0].elapsed_time(events[2])*1000,wall])
                    if args.diagnose_stages:
                        if iteration>=args.warmup:
                            if backend=='native':stage_samples.append(dict(native_bridge=native_trace.snapshot()))
                            else:
                                # Both operation buffers survive until the next pair.
                                # Read after completion, before validation launches.
                                stage_samples.append(dict(device=ep.stage_timing(),bridge=hep.trace.snapshot()))
                        dist.barrier()  # diagnostic reads must not skew peer arrival next iteration
                    if iteration!=args.warmup+args.iterations-1:del result,output
                measured_loop_seconds+=time.perf_counter()-loop_start
                check_start=time.perf_counter();last=check_dispatch(result,False);del last
                check_combine(output,expected);del result,output,expert_output
                status=metrics=None
                if backend!='native':
                    expected_sequence+=ep.pair_epochs*(args.warmup+args.iterations)
                    status=ep.synchronize();metrics=ep.execution_metrics()
                    if status['sequence']!=expected_sequence:raise RuntimeError('sequence discontinuity')
                    if metrics['plan_calls']!=int(backend=='multipath'):raise RuntimeError('planner mode mismatch after policy switch')
                    if args.integrated_ccu and ep.schedule['integration']=='native_layout':
                        if metrics['payload_rounds']!=1 or metrics['count_rounds'] or metrics['control_rounds']:
                            raise RuntimeError('native-layout CCU unexpectedly repeated count/control exchange')
                    elif metrics['payload_rounds']!=ep.schedule['combine_stages'] or metrics['cached_phases']!=ep.schedule['combine_stages']:
                        raise RuntimeError('Combine executed an unexpected transport schedule')
                    if not (args.integrated_ccu and ep.schedule['integration']=='native_layout') and (metrics['control_rounds']!=1 or metrics['count_rounds']!=0):
                        raise RuntimeError('Combine lost the count-reuse control exchange')
                    if backend=='direct' and status['relay_bytes']:raise RuntimeError('direct published alternate bytes')
                oracle_seconds+=time.perf_counter()-check_start
                gathered=[None]*world;dist.all_gather_object(gathered,dict(samples=samples,status=status,metrics=metrics,numeric_error=numeric_error,stage_samples=stage_samples))
                if rank==0:rounds.append(dict(backend=backend,timings=slowest_timings(gathered),ranks=gathered))
                print(f'MOE_REPLAY_ROUND_PASS rank={rank} step={index} backend={backend} sequence={expected_sequence}',flush=True)
            walls=[None]*world;dist.all_gather_object(walls,dict(prepare_seconds=prepare_seconds,oracle_seconds=oracle_seconds,rebind_seconds=rebind_seconds,
                measured_loop_seconds=measured_loop_seconds,case_wall_seconds=time.perf_counter()-case_started))
            if rank==0:
                timings={b:{s:statistics.mean(r['timings'][s]['p50_us'] for r in rounds if r['backend']==b)
                            for s in ('dispatch','combine','pair','host_pair')} for b in ('native','direct','multipath')}
                report=dict(scope=SCOPE,status='CORRECT',signature=signature,selection=selection,workload=replay['identity'],
                    timing_mode='diagnostic_instrumented' if args.diagnose_stages else 'performance',
                    timings=timings,rounds=rounds,wall_breakdown_by_rank=walls,identity=identity,
                    includes=['quantization','permutation','counts','dispatch','expert_layout','inverse_permutation','weighted_combine','host_bridge'],
                    excludes=['router','expert_GEMM','initialization','input_preparation','oracles'],
                    precision=dict(dispatch=args.dtype,combine='bf16',native_quant_type=str(quant.quant_type)),
                    context_creations_per_rank=1,schedule=ep.schedule,activations_and_weights='synthetic; token counts/top-k routes are real')
                write_json(args.output_dir/f'step_{index:04d}.json',report);reports.append(report)
                summary=summarize(reports,indices);write_json(args.output_dir/'summary.json',summary)
                print('MOE_REPLAY_PROGRESS',json.dumps(dict(step=index,completed=len(reports),total=len(indices),timings=timings)),flush=True)
            dist.barrier()
        ep.close();dist.destroy_process_group(hccl)
        if rank==0:print('MOE_REPLAY_SUITE_PASS',json.dumps(summarize(reports,indices)),flush=True)
    dist.destroy_process_group()


if __name__=='__main__':main()
