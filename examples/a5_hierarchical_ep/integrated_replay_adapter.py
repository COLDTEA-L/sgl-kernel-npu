"""Replay the model-facing dispatcher, with native operators on both sides.

This adapter changes only group binding and policy between complete pairs. It
never substitutes the old custom MoE data path for single-node native processing.
"""
import ctypes as C
from dataclasses import replace

from native_replay_adapter import NativeReplay


class IntegratedReplay:
    def __init__(self, args, group, cpu_group, world, rank, token_bound, capacity, quant):
        import torch
        from vllm_ascend.ops.fused_moe.ccu_config import CcuMoeConfig
        from vllm_ascend.ops.fused_moe.ccu_dispatcher import TokenDispatcherWithCcu

        class BoundCcu(TokenDispatcherWithCcu):
            @property
            def ep_group(self):return group
            @property
            def ep_size(self):return world
            @property
            def ep_rank(self):return rank

        if args.nodes is None:
            raise ValueError('--integrated-ccu requires explicit --nodes in EP rank order')
        nodes=[int(v) for v in args.nodes.split(',')]
        config=CcuMoeConfig.parse(dict(backend='ccu_multipath', library=str(args.library.resolve()),
            nodes=nodes,dies=args.dies,token_bound=token_bound,capacity=capacity,
            aiv_blocks=args.dispatch_aiv,producer_sync=False),world,6)
        if args.dispatch_aiv!=args.combine_aiv:
            raise ValueError('integrated CCU replay uses a common aiv_blocks setting')
        self.dispatcher=BoundCcu(ccu_config=config,hidden_dim=args.width,cpu_group=cpu_group,
            top_k=6,num_experts=384,num_local_experts=384//world)
        self.dispatcher._ensure_runtime(quant.dispatch_with_quant)
        self.runtime=self.dispatcher.runtime
        self.provider=NativeReplay('ALLTOALL',self.dispatcher,quant,world,rank)
        self.world,self.token_bound,self.capacity=world,token_bound,capacity
        if config.hierarchical:
            words=(C.c_uint64*5)()
            self.runtime.lib.hep_execution_schedule.argtypes=[C.c_void_p,C.c_void_p]
            self.runtime.check(self.runtime.lib.hep_execution_schedule(self.runtime.handle,words))
            self.schedule=dict(zip(('single_group','dispatch_stages','combine_stages','dispatch_epochs','combine_epochs'),words))
        else:
            self.schedule=dict(single_group=1,dispatch_stages=1,combine_stages=1,
                dispatch_epochs=2 if quant.dispatch_with_quant else 1,combine_epochs=1)
        self.pair_epochs=self.schedule['dispatch_epochs']+self.schedule['combine_epochs']
        self.schedule['integration']='native_layout' if not config.hierarchical else 'hierarchical'
        self.schedule['statistics']='native_hccl' if not config.hierarchical else 'ccu'
        self.profiles=3 if config.hierarchical else 4
        self.quant=quant

    def bind(self,x,routes,experts,weights,direct):
        config=replace(self.dispatcher.ccu_config,backend='ccu_direct' if direct else 'ccu_multipath')
        self.dispatcher.ccu_config=config
        self.runtime.config=config
        logical=routes*(384//self.world)+experts
        self.provider.bind(x,logical,weights,self.token_bound)

    def dispatch(self):return self.provider.dispatch()
    def combine(self,y,metadata):return self.provider.combine(y,metadata)

    def quantize(self,x):
        import torch
        from vllm_ascend.device.device_op import DeviceOperator
        if not self.quant.dispatch_with_quant:return x,None
        if not x.shape[0]:
            return torch.empty(x.shape,dtype=torch.float8_e4m3fn,device=x.device),torch.empty((0,x.shape[1]//32),dtype=torch.uint8,device=x.device)
        return DeviceOperator.npu_dynamic_quant(x,act_quant_type=torch.float8_e4m3fn,use_mxfp_quant=True)

    def synchronize(self):
        return dict(zip(('error','received','experts','packed','phase','relay_bytes','relay_flows','sequence'),self.runtime.synchronize()))

    def execution_metrics(self):
        d=self.runtime.metrics()
        return dict(plan_calls=d[0],metadata_rounds=d[1],payload_rounds=d[2],plan_phase=d[3],
            relay_bytes=d[4:8],relay_flows=d[8:12],count_rounds=d[12],control_rounds=d[13],cached_phases=d[14],
            metadata_sent_bytes=d[15],aiv_blocks=d[16],model_peak_before=d[17],model_peak_after=d[18],
            plan_accepted=d[19],node_alternate_flows=d[20],half_split_peak=d[21],selected_policy=d[22])

    def close(self):self.dispatcher.close()
