"""Correctness-first PyTorch adapter. The C API itself enqueues asynchronously.

This adapter synchronizes producers before entering the external C API because
torch_npu can have a host task queue. Do not use its timings as kernel latency.
All ranks must call create/dispatch/combine in the same order on one stream.
"""
import ctypes as C
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from topology_config import normalize_dies


class HierarchicalEP:
    def __init__(self, tokens, width, topk, groups, nodes, dies=None, capacity=None,
                 max_paths=8, enable_l1=False, manifest=None, library=None,
                 dispatch_dtype=torch.float8_e4m3fn, combine_dtype=torch.bfloat16, direct_only=False,
                 dispatch_aiv=1, combine_aiv=1, reuse_counts=True, local_tokens=None):
        if not dist.is_initialized() or dist.get_backend() != "gloo":
            raise ValueError("initialize the Gloo control process group first")
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.device = torch.device("npu", torch.npu.current_device())
        dtype_ids = {torch.float32: 0, torch.bfloat16: 1, torch.float8_e4m3fn: 2}
        if dispatch_dtype not in dtype_ids or combine_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("dispatch supports FP32/BF16/MXFP8 E4M3FN; combine supports FP32/BF16")
        self.dispatch_dtype, self.combine_dtype = dispatch_dtype, combine_dtype
        self.expert_scales = None
        self.token_bound = tokens
        self.tokens = tokens if local_tokens is None else local_tokens
        if not isinstance(self.tokens, int) or not 0 <= self.tokens <= tokens:
            raise ValueError("local_tokens must be in [0, common tokens bound]")
        self.width, self.topk = width, topk
        self.capacity = capacity or self.world * tokens * topk
        self.stream = torch.npu.current_stream()
        self.pending = []
        self.active = False
        self.handle = C.c_void_p()
        self.lib = C.CDLL(str(library or Path(__file__).parent / "build/libhierarchical_ep.so"),
                          mode=C.RTLD_GLOBAL)
        u, p = C.c_uint32, C.c_void_p
        self.lib.hep_last_error.restype = C.c_char_p
        self.lib.hep_root_bytes.restype = u
        self.lib.hep_get_root.argtypes = [p]
        self.lib.hep_create_v2.argtypes = [u]*6 + [p]*3 + [u]*2 + [C.c_char_p, p, p, u, u, p]
        self.lib.hep_dispatch_v2.argtypes = [p]*12
        self.lib.hep_record_bytes.argtypes = [p, p]
        self.lib.hep_combine.argtypes = [p]*4 + [u, p]
        self.lib.hep_synchronize.argtypes = [p, p]
        self.lib.hep_debug_plan.argtypes = [p, p]
        self.lib.hep_close.argtypes = [p]
        self.lib.hep_mailbox_probe.argtypes = [p, p, u, p]
        self.lib.hep_set_direct_only.argtypes = [p, u]
        # Traffic-matrix communication test entry (no packing / no reduction).
        self.lib.hep_matrix_prepare.argtypes = [p, p, p, C.c_uint64, p, C.c_uint64, p]
        self.lib.hep_matrix_run.argtypes = [p, p, u]
        self.lib.hep_matrix_run_mode.argtypes = [p, p, u]
        self.lib.hep_matrix_read.argtypes = [p, p, C.c_uint64]
        self.lib.hep_execution_metrics.argtypes = [p, p]
        self.lib.hep_execution_metrics_v2.argtypes = [p, p]
        self.lib.hep_execution_metrics_v3.argtypes = [p, p]
        self.lib.hep_plan_timing.argtypes = [p, p]
        self.lib.hep_stage_timing.argtypes = [p, p, C.c_uint64]
        self.lib.hep_configure.argtypes = [p, u, u, u]
        self.lib.hep_set_local_tokens.argtypes = [p, u]
        self.lib.hep_prepare_iteration.argtypes = [p, u, u]
        self.lib.hep_execution_schedule.argtypes = [p, p]
        dies = normalize_dies(dies, self.world)
        if any(len(v) != self.world for v in (groups, nodes, dies)):
            raise ValueError("topology arrays must have WORLD_SIZE entries")
        self.plan_node = nodes[self.rank]
        arrays = [(u*self.world)(*v) for v in (groups, nodes, dies)]
        roots = []
        for _ in range(2):
            root = C.create_string_buffer(self.lib.hep_root_bytes())
            if self.rank == 0:
                self._check(self.lib.hep_get_root(root))
            payload = [root.raw if self.rank == 0 else None]
            dist.broadcast_object_list(payload, src=0)
            C.memmove(root, payload[0], len(payload[0]))
            roots.append(root)
        self._check(self.lib.hep_create_v2(self.rank, self.world, tokens, width, topk,
                    self.capacity, *arrays, max_paths, int(enable_l1),
                    str(manifest).encode() if manifest else None, *roots,
                    dtype_ids[dispatch_dtype], dtype_ids[combine_dtype], C.byref(self.handle)))
        self._check(self.lib.hep_set_direct_only(self.handle, int(direct_only)))
        self._check(self.lib.hep_configure(self.handle, dispatch_aiv, combine_aiv, int(reuse_counts)))
        self._check(self.lib.hep_set_local_tokens(self.handle, self.tokens))
        data = (C.c_uint64*5)()
        self._check(self.lib.hep_execution_schedule(self.handle, data))
        self.schedule = dict(zip(('single_group','dispatch_stages','combine_stages','dispatch_epochs','combine_epochs'),data))
        self.pair_epochs = self.schedule['dispatch_epochs']+self.schedule['combine_epochs']

    def prepare_iteration(self, tokens, *, direct_only=False):
        """Reuse a registered context after Combine; never between Dispatch/Combine.

        Synchronization belongs to the call boundary, outside timed kernels.
        Common allocation bounds stay fixed; no token padding is transmitted.
        """
        if self.active:
            raise RuntimeError("combine must consume the previous dispatch")
        if not isinstance(tokens, int) or not 0 <= tokens <= self.token_bound:
            raise ValueError("actual tokens exceed the registered bound")
        self._check(self.lib.hep_prepare_iteration(self.handle, tokens, int(direct_only)))
        self.tokens = tokens
        self.pending.clear()

    def mailbox_probe(self, rounds=64):
        status = (C.c_uint64*8)()
        code = self.lib.hep_mailbox_probe(self.handle, self._stream(), rounds, status)
        if code:
            raise RuntimeError(f"{self.lib.hep_last_error().decode()}; probe_status={list(status)}")
        return dict(error=status[0], echo=status[1], sent=status[2], completed=status[3], sequence=status[7])

    def _check(self, code):
        if code:
            raise RuntimeError(self.lib.hep_last_error().decode())

    def _tensor(self, tensor, shape, dtype):
        if tensor.device != self.device or tensor.dtype != dtype or tuple(tensor.shape) != tuple(shape):
            raise ValueError(f"expected {self.device} {dtype} shape={shape}")
        if not tensor.is_contiguous():
            raise ValueError("contiguous tensors required")
        self.pending.append(tensor)
        return tensor.data_ptr()

    def _background(self, value):
        return 0 if value is None else self._tensor(value, (2,), torch.int64)

    def _stream(self):
        if not self.handle:
            raise RuntimeError("closed handle")
        if torch.npu.current_device() != self.device.index:
            raise RuntimeError("wrong current NPU device")
        if torch.npu.current_stream().npu_stream != self.stream.npu_stream:
            raise RuntimeError("use the original stream")
        self.stream.synchronize()
        return self.stream.npu_stream

    def dispatch(self, hidden, ranks, experts, weights, l1_background=None, *, dynamic_scale=None):
        """Dispatch; MXFP8 scales are also available as self.expert_scales.

        BF16/FP16/FP32 input to an MXFP8 handle is quantized by the official
        device op (block_size=32, scale_alg=0). Prequantized FP8 requires scale.
        Nonquantized handles copy payload bits without conversion.
        """
        if self.active:
            raise RuntimeError("combine must consume the preceding dispatch")
        scale_ptr = 0
        self.expert_scales = None
        if self.dispatch_dtype == torch.float8_e4m3fn:
            self._tensor(hidden, (self.tokens, self.width), hidden.dtype)
            if hidden.dtype != torch.float8_e4m3fn:
                if hidden.dtype not in (torch.bfloat16, torch.float16, torch.float32) or dynamic_scale is not None:
                    raise ValueError("MX quantization requires floating input without preexisting scales")
                if self.tokens:
                    hidden, dynamic_scale = torch_npu.npu_dynamic_mx_quant(
                        hidden, dst_type=torch.float8_e4m3fn, block_size=32, scale_alg=0)
                else:
                    hidden = torch.empty((0,self.width),dtype=torch.uint8,device=self.device).view(self.dispatch_dtype)
                    dynamic_scale = torch.empty((0,(self.width+63)//64,2),dtype=torch.uint8,device=self.device)
            if dynamic_scale is None:
                raise ValueError("prequantized FP8 input requires E8M0 dynamic_scale")
            scale_dtype = getattr(torch, "float8_e8m0fnu", None)
            if dynamic_scale.dtype not in (torch.uint8, scale_dtype):
                raise ValueError("MX scales must contain raw E8M0 bytes, not FP32 scales")
            pairs = (self.width+63)//64
            if not dynamic_scale.is_contiguous() or tuple(dynamic_scale.shape) not in (
                    (self.tokens, pairs, 2), (self.tokens, pairs*2)):
                raise ValueError("MX scale layout must be [T,ceil(H/64),2] or its flattened last two axes")
            dynamic_scale = dynamic_scale.view(torch.uint8).reshape(self.tokens, pairs, 2)
            scale_ptr = self._tensor(dynamic_scale, (self.tokens, pairs, 2), torch.uint8)
            self.expert_scales = torch.zeros((self.capacity, pairs, 2), dtype=torch.uint8, device=self.device)
            self.pending.append(self.expert_scales)
            # Allocate through byte storage; no FP8 fill arithmetic is needed.
            output = torch.zeros((self.capacity, self.width), dtype=torch.uint8, device=self.device).view(self.dispatch_dtype)
        else:
            if dynamic_scale is not None:
                raise ValueError("scales are only accepted for MXFP8 dispatch")
            output = torch.zeros((self.capacity, self.width), dtype=self.dispatch_dtype, device=self.device)
        args = [self._tensor(hidden, (self.tokens, self.width), self.dispatch_dtype),
                self._tensor(ranks, (self.tokens, self.topk), torch.int32),
                self._tensor(experts, (self.tokens, self.topk), torch.int32),
                self._tensor(weights, (self.tokens, self.topk), torch.float32),
                self._background(l1_background)]
        ids = torch.zeros(self.capacity, dtype=torch.int32, device=self.device)
        count = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.pending.extend((output, ids, count))
        self._check(self.lib.hep_dispatch_v2(self.handle, self._stream(), *args,
                    output.data_ptr(), ids.data_ptr(), count.data_ptr(), scale_ptr,
                    self.expert_scales.data_ptr() if self.expert_scales is not None else 0))
        self.active = True
        return output, ids, count

    def dispatch_with_scales(self, *args, **kwargs):
        output, ids, count = self.dispatch(*args, **kwargs)
        return output, ids, count, self.expert_scales

    def record_bytes(self):
        sizes = (C.c_uint64*3)()
        self._check(self.lib.hep_record_bytes(self.handle, sizes))
        return dict(zip(("dispatch", "combine", "fp32_accumulator"), sizes))

    def combine(self, expert_output, l1_background=None, already_weighted=False):
        if not self.active:
            raise RuntimeError("dispatch required")
        ptr = self._tensor(expert_output, (self.capacity, self.width), self.combine_dtype)
        background = self._background(l1_background)
        output = torch.zeros((self.tokens, self.width), dtype=self.combine_dtype, device=self.device)
        self.pending.append(output)
        self._check(self.lib.hep_combine(self.handle, self._stream(), ptr, background,
                                        int(already_weighted), output.data_ptr()))
        self.active = False
        return output

    def synchronize(self):
        status = (C.c_uint64*8)()
        code = self.lib.hep_synchronize(self.handle, status)
        if code:
            raise RuntimeError(f"{self.lib.hep_last_error().decode()}; status={list(status)}")
        self.pending.clear()
        return dict(zip(("error", "received", "experts", "packed", "phase",
                         "relay_bytes", "relay_flows", "sequence"), status))

    def close(self):
        if self.handle:
            self._stream()
            self._check(self.lib.hep_close(self.handle))
            self.handle = C.c_void_p()
            self.pending.clear()

    def debug_plan(self):
        rows = (C.c_uint64*(self.world*6))()
        self._check(self.lib.hep_debug_plan(self.handle, rows))
        names = ("peer", "direct_bytes", "alternate_bytes", "path", "kind", "helper")
        return [dict(zip(names, rows[6*p:6*p+6])) for p in range(self.world)
                if rows[6*p+1] or rows[6*p+2]]

    def plan_timing(self):
        data = (C.c_uint64*9)()
        self._check(self.lib.hep_plan_timing(self.handle, data))
        return list(data)

    def stage_timing(self):
        """Last Dispatch and Combine per-core stamps; diagnostic SYS_CNT ticks."""
        data = (C.c_uint64*(2*16*32))()
        self._check(self.lib.hep_stage_timing(self.handle, data, len(data)))
        return {op: [list(data[(i*16+core)*32:(i*16+core+1)*32]) for core in range(16)]
                for i, op in enumerate(('dispatch', 'combine'))}

    def execution_metrics(self):
        data = (C.c_uint64*23)()
        self._check(self.lib.hep_execution_metrics_v3(self.handle, data))
        return dict(plan_calls=data[0], metadata_rounds=data[1], payload_rounds=data[2],
                    plan_phase=data[3], relay_bytes=list(data[4:8]), relay_flows=list(data[8:12]),
                    count_rounds=data[12], control_rounds=data[13], cached_phases=data[14],
                    metadata_sent_bytes=data[15], aiv_blocks=data[16],
                    model_peak_before=data[17], model_peak_after=data[18],
                    plan_accepted=data[19], node_alternate_flows=data[20],
                    half_split_peak=data[21], selected_policy=data[22],
                    plan_scope="physical_node", plan_node=self.plan_node)
