"""CPU-only audit of the installed A5 selector and full-MoE report semantics."""
import ast
from collections import Counter
from enum import Enum
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

SCOPE='real_moe_bf16_to_expert_layout_to_bf16_v2'
ORDER=('native','direct','multipath','multipath','direct','native')


class Comm(Enum):
    MC2=1
    ALLTOALL=2
    ALLGATHER=3
    FUSED_MC2=4


def selector_from_source(root):
    """Execute the upstream function AST, not a second hand-written policy.

    The supported contract is A5 TP1/PP1, EP enabled, no LoRA, fused MC2 off.
    The runtime also calls the imported original selector and checks agreement.
    """
    path=Path(root)/'vllm_ascend/ascend_forward_context.py'
    source=path.read_text();tree=ast.parse(source)
    limit=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
               and any(isinstance(t,ast.Name) and t.id=='_MC2_TOKENS_PER_RANK_LIMIT' for t in n.targets))
    name='_select_capacity_and_world_size_moe_comm_method'
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    for arg in fn.args.args:arg.annotation=None
    fn.returns=None
    namespace=dict(MoECommType=Comm,QuantType=SimpleNamespace(NONE=0),
                   get_ascend_config=lambda:SimpleNamespace(enable_fused_mc2=0))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(path),'exec'),namespace)
    if not isinstance(limit,int) or limit<1:raise ValueError('invalid MC2 limit')
    def choose(tokens,world,capacity):
        cfg=SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace(num_experts_per_tok=6)),
                            parallel_config=SimpleNamespace(world_size_across_dp=world))
        return namespace[name](tokens,cfg,capacity).name
    return choose,dict(path=str(path),sha256=hashlib.sha256(source.encode()).hexdigest(),mc2_rank_limit=limit,
                      function=name,contract='A5 TP1 PP1 EP enabled no LoRA enable_fused_mc2=0')


def step_counts(group,world):
    if world not in (8,16,32,64):raise ValueError('route expansion supports EP8/16/32/64')
    factor=world//8
    return [n//factor+int(slot<n%factor) for n in group['source_tokens'] for slot in range(factor)]


def decisions(meta,indices,world,choose,limit,capacity=None):
    if capacity is not None and not 1<=capacity<=limit:raise ValueError('MC2 capacity outside upstream TP1 limit')
    rows=[]
    for index in indices:
        counts=step_counts(meta['groups'][index],world);largest=max(counts)
        if capacity is None and largest<=limit:
            raise ValueError(f'step {index} max_tokens={largest} <= MC2 limit={limit}; provide actual --mc2-capacity from model runtime')
        selected=choose(largest,world,capacity if capacity is not None else limit)
        if selected not in ('MC2','ALLTOALL'):
            raise ValueError(f'{selected} cannot be compared as a dispatch/combine-only baseline')
        rows.append(dict(index=index,call=meta['groups'][index]['call'],local_tokens=counts,max_tokens=largest,
                         native=selected,capacity=capacity,capacity_upper_bound=limit,
                         selection_evidence='actual_capacity' if capacity is not None else 'exceeds_upstream_capacity_upper_bound'))
    return rows


def summarize(reports,requested):
    import math
    if not reports:return dict(status='PARTIAL',completed_steps=[],requested_steps=requested)
    signature=reports[0]['signature'];indices=[]
    timing_mode=reports[0].get('timing_mode','performance')
    for report in reports:
        if report['scope']!=SCOPE or report['status']!='CORRECT' or report['signature']!=signature:
            raise ValueError('incompatible or unvalidated report')
        if report.get('timing_mode','performance')!=timing_mode:raise ValueError('mixed diagnostic/performance reports')
        index=report['workload']['step_index'];indices.append(index)
        if [r['backend'] for r in report['rounds']]!=list(ORDER):raise ValueError('incomplete ABC-CBA')
        for backend in ('native','direct','multipath'):
            for value in report['timings'][backend].values():
                if not math.isfinite(value) or value<=0:raise ValueError('invalid timing')
    if len(indices)!=len(set(indices)):raise ValueError('duplicate calls')
    totals={b:{s:sum(r['timings'][b][s] for r in reports) for s in ('dispatch','combine','pair','host_pair')}
            for b in ('native','direct','multipath')}
    result=dict(scope=SCOPE,signature=signature,status='COMPLETE' if sorted(indices)==sorted(requested) else 'PARTIAL',
                completed_steps=indices,requested_steps=requested,call_p50_sum_us=totals,
                native_methods=dict(Counter(r['selection']['native'] for r in reports)),
                comparisons={},comparison_unit='percent_reduction',timing_mode=timing_mode,
                total_tokens=sum(r['workload']['tokens'] for r in reports))
    if timing_mode=='diagnostic_instrumented':
        result['note']='Instrumented diagnostic only; no performance comparisons. Read stage_samples.'
        return result
    for name,a,b in (('direct_vs_native','native','direct'),('multipath_vs_native','native','multipath'),
                     ('multipath_vs_direct','direct','multipath')):
        result['comparisons'][name]={s:100*(1-totals[b][s]/totals[a][s]) for s in totals[a]}
    result['note']='Sum matched per-call round P50; no mixing raw communication or prequantized-input reports.'
    return result


def check_native_source(root):
    from check_vllm_baseline_source import check
    info=check(root);info.pop('source',None)
    file=Path(root)/'vllm_ascend/ops/fused_moe/token_dispatcher.py'
    tree=ast.parse(file.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TokenDispatcherWithMC2')
    methods={n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)}
    for name,expected in [('get_dispatch_mc2_kwargs',['self','token_dispatch_input']),
                          ('get_combine_mc_kwargs',['self','hidden_states','combine_metadata'])]:
        if [a.arg for a in methods[name].args.args]!=expected:raise ValueError('MC2 upstream ABI changed')
    assigned={t.attr for n in ast.walk(methods['__init__']) if isinstance(n,ast.Assign)
              for t in n.targets if isinstance(t,ast.Attribute) and isinstance(t.value,ast.Name) and t.value.id=='self'}
    expected={'moe_all_to_all_group_name','ep_rank_id','ep_world_size','need_extra_args',
              'need_shared_expert_args','mc2_comm_alg','need_expert_scale','max_num_tokens_per_rank','global_bs'}
    if assigned!=expected:raise ValueError(f'MC2 binding fields changed: {assigned ^ expected}')
    info['mc2_binding_fields']=sorted(assigned)
    return info
