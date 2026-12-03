"""Native configuration lifetime shared by the runtime preflight and replay.

Setting vLLM's current config does not initialize Ascend's process singleton.
Use the installed factory; do not synthesize the singleton or replace its guards.
"""
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path


@contextmanager
def native_replay_runtime():
    from vllm.config import VllmConfig, set_current_vllm_config

    # Real upstream config (no model weights). The selector's small namespace
    # in benchmark_moe_replay.py is deliberately NOT used for initialization.
    vllm_config = VllmConfig()
    with set_current_vllm_config(vllm_config):
        from vllm_ascend import ascend_config

        ascend_config.init_ascend_config(vllm_config)
        # Read back the published singleton, rather than relying on the factory's
        # return value (some installed versions return None).
        config = ascend_config.get_ascend_config()
        from vllm_ascend.device.hardware_profile import get_current_hardware_profile
        from vllm_ascend.quantization.utils import get_dynamic_mx_quant_scale_alg

        policy = get_current_hardware_profile().moe_comm_policy.name
        scale_alg = get_dynamic_mx_quant_scale_alg()
        if policy != 'CAPACITY_AND_WORLD_SIZE':
            raise RuntimeError('requires reviewed A5 hardware policy')
        if config.enable_fused_mc2 or scale_alg != 0:
            raise RuntimeError('contract requires non-fused MoE and MX scale_alg=0; '
                               'fused GEMM cannot be a dispatch-only baseline')
        source = Path(inspect.getfile(ascend_config))
        yield dict(config_class=type(vllm_config).__name__,
                   hardware_policy=policy, enable_fused_mc2=int(config.enable_fused_mc2),
                   dynamic_mx_quant_scale_alg=int(scale_alg),
                   ascend_config_sha256=hashlib.sha256(source.read_bytes()).hexdigest())


def main():
    """Import and initialize installed packages, without distributed/CCU setup."""
    import json
    import torch
    import torch_npu  # register the same backend used by the benchmark

    with native_replay_runtime() as report:
        # Import the actual dispatcher and construct the actual precision
        # descriptors. No mocks, tensor allocation or operator execution here.
        from vllm_ascend.ops.fused_moe import token_dispatcher
        from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams, MoEMxfpParams
        from vllm_ascend.quantization.quant_type import QuantType

        MoEQuantParams()
        MoEQuantParams(quant_type=QuantType.W4A8MXFP,
                      mxfp=MoEMxfpParams(act_quant_type=torch.float8_e4m3fn, use_bf16=True))
        report.update(torch=torch.__version__, torch_npu=torch_npu.__version__,
                      dispatcher_source=inspect.getfile(token_dispatcher),
                      profiles=['BF16', 'W4A8MXFP'], distributed_initialized=False,
                      ccu_registered=False, operator_executed=False)
        print('NATIVE_REPLAY_RUNTIME_PASS ' + json.dumps(report, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
