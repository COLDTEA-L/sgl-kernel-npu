"""Bind the installed vLLM dispatchers to the replay EP group.

All data-processing and communication methods execute upstream. MC2 setup binds
only communicator/capacity fields normally provided by the model runtime; uniform
prefill padding and its active mask are included in the measured dispatch call.
"""


class NativeStageHooks:
    """Diagnostic-only boundary hooks; upstream methods and buffers unchanged."""
    def _dispatch_preprocess(self,*args,**kwargs):
        self.replay_stage_trace.mark('dispatch_enter')
        result=super()._dispatch_preprocess(*args,**kwargs)
        self.replay_stage_trace.mark('dispatch_prepared')
        return result

    def _dispatch_postprocess(self,*args,**kwargs):
        self.replay_stage_trace.mark('dispatch_post_begin')
        result=super()._dispatch_postprocess(*args,**kwargs)
        self.replay_stage_trace.mark('dispatch_done')
        return result

    def _combine_preprocess(self,*args,**kwargs):
        self.replay_stage_trace.mark('combine_enter')
        result=super()._combine_preprocess(*args,**kwargs)
        self.replay_stage_trace.mark('combine_prepared')
        return result

    def _combine_postprocess(self,*args,**kwargs):
        self.replay_stage_trace.mark('combine_post_begin')
        result=super()._combine_postprocess(*args,**kwargs)
        self.replay_stage_trace.mark('combine_done')
        return result


def make_native(native, group, capacity, world, rank,stage_trace=None):
    import torch
    import torch.distributed as dist
    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

    class GroupAllToAll(native.TokenDispatcherWithAll2AllV):
        @property
        def ep_group(self):return group
        @property
        def ep_rank(self):return rank
        @property
        def ep_size(self):return world

    if stage_trace is None:
        BoundAllToAll=GroupAllToAll  # performance path has no diagnostic hooks
    else:
        class BoundAllToAll(NativeStageHooks,GroupAllToAll):
            replay_stage_trace=stage_trace

    class BoundMC2(native.TokenDispatcherWithMC2):
        def __init__(self):
            # No model/group singleton patching: keep upstream get_*_kwargs,
            # token_dispatch and token_combine intact. Fields mirror __init__.
            native.MoETokenDispatcher.__init__(self,top_k=6,num_experts=384)
            backend=group._get_backend(torch.device('npu'))
            self.moe_all_to_all_group_name=backend.get_hccl_comm_name(dist.get_rank(group))
            self.ep_rank_id=rank;self.ep_world_size=world
            profile=get_current_hardware_profile()
            self.need_extra_args=profile.supports(HardwareCapability.MOE_DISPATCH_EXTRA_ARGS)
            self.need_shared_expert_args=profile.supports(HardwareCapability.MOE_DISPATCH_SHARED_EXPERT_ARGS)
            self.mc2_comm_alg=get_ascend_config().get_mc2_comm_alg()
            self.need_expert_scale=self.mc2_comm_alg=='hierarchy'
            self.max_num_tokens_per_rank=capacity
            self.global_bs=0  # A5 uniform prefill; padding is masked, never extra routed records

    return BoundAllToAll,BoundMC2


class NativeReplay:
    def __init__(self,method,dispatcher,quant,world,rank):
        import torch
        self.method=method;self.dispatcher=dispatcher;self.quant=quant;self.world=world;self.rank=rank
        self.expert_map=torch.full((384,),-1,dtype=torch.int32,device='npu')
        self.expert_map[rank*(384//world):(rank+1)*(384//world)]=torch.arange(384//world,dtype=torch.int32,device='npu')

    def bind(self,x,logical_ids,weights,max_tokens):
        import torch
        self.x=x;self.ids=logical_ids;self.weights=weights;self.max_tokens=max_tokens
        self.active=torch.arange(max_tokens,device=x.device)<x.shape[0]

    def dispatch(self):
        import torch
        import torch.nn.functional as F
        from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoETokenDispatchInput
        from vllm_ascend.ops.fused_moe.dataclass.router_input import MoeRouterInput
        x,ids,weights=self.x,self.ids,self.weights
        if self.method=='MC2':
            extra=self.max_tokens-x.shape[0]
            if extra:
                x=F.pad(x,(0,0,0,extra));ids=F.pad(ids,(0,0,0,extra));weights=F.pad(weights,(0,0,0,extra))
        routing=MoeRouterInput(expert_map=self.expert_map,global_redundant_expert_num=0,
            mc2_mask=self.active if self.method=='MC2' else None,apply_router_weight_on_input=False)
        result=self.dispatcher.token_dispatch(MoETokenDispatchInput(hidden_states=x,topk_weights=weights,
            topk_ids=ids,routing=routing,quant=self.quant))
        if result.group_list_type==1:counts=result.group_list
        elif result.group_list_type==0:
            counts=torch.diff(result.group_list,prepend=torch.zeros_like(result.group_list[:1]))
        else:raise RuntimeError('unknown native expert group_list convention')
        return result.hidden_states,result.dynamic_scale if self.quant.is_quant else None,counts,result.combine_metadata

    def validate_combine_contract(self,expert_output,metadata):
        if self.method=='MC2':
            kwargs=self.dispatcher.get_combine_mc_kwargs(expert_output,metadata)
            if kwargs['comm_quant_mode']!=0:
                raise RuntimeError('NATIVE_PRECISION_NOT_COMPARABLE: native MC2 Combine uses comm_quant_mode='
                    +str(kwargs['comm_quant_mode'])+' while HEP uses BF16 communication. Do not silently force AllToAllV or disable native quantization.')

    def combine(self,y,metadata):
        result=self.dispatcher.token_combine(y,metadata)
        return result[:self.x.shape[0]] if self.method=='MC2' else result
