"""Optional CPU check against real upstream source; no imported vLLM/NPU ops."""
import argparse
import ast
from pathlib import Path
from types import SimpleNamespace as NS
from vllm_replay_contract import selector_from_source,check_native_source

p=argparse.ArgumentParser(description=__doc__);p.add_argument('root');args=p.parse_args()
check_native_source(args.root);choose,info=selector_from_source(args.root)
assert choose(512,8,512)=='MC2'
assert choose(513,8,512)=='ALLTOALL'
assert choose(257,8,256)=='ALLTOALL'
assert choose(256,8,256)=='MC2'
assert choose(1024,4,512)=='ALLGATHER'
path=Path(args.root)/'vllm_ascend/ops/fused_moe/token_dispatcher.py'
tree=ast.parse(path.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TokenDispatcherWithMC2')
fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='get_combine_mc_kwargs')
for arg in fn.args.args:arg.annotation=None
fn.returns=None
namespace=dict(QuantType=NS(W8A8MXFP=3,W4A8MXFP=6),get_ascend_config=lambda:NS(combine_quant_mode=0),
               torch=NS(float32='float32',int32='int32',empty=lambda *a,**k:'empty'))
exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(path),'exec'),namespace)
self=NS(moe_expert_num=384,global_bs=0,moe_all_to_all_group_name='comm',ep_world_size=8,ep_rank_id=0,
        mc2_comm_alg='fullmesh',need_extra_args=True)
for q,mode in ((3,4),(6,0)):
    metadata=NS(expert_map=list(range(384)),topk_ids='ids',topk_weights=NS(to=lambda dtype:'weights'),
        ep_recv_counts='counts',tp_recv_counts='tp',assist_info_for_combine='assist',expand_scales=None,
        quant=NS(quant_type=q,comm_quant_mode=None,dispatch_with_quant=True),mc2_mask='mask')
    kwargs=namespace['get_combine_mc_kwargs'](self,NS(device='npu'),metadata)
    assert kwargs['comm_quant_mode']==mode
    assert kwargs['x_active_mask']=='mask'
print('NATIVE_SELECTOR_SOURCE_PASS boundary=512/513 MC2_W4A8_combine=0 MC2_W8A8_combine=4 (CPU source only)')
