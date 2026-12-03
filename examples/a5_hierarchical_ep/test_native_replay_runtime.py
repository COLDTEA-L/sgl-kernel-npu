"""CPU-only lifetime/guard regression, not an installed-vLLM runtime test."""
from contextlib import contextmanager
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from native_replay_runtime import native_replay_runtime


class RuntimeTest(unittest.TestCase):
    @contextmanager
    def installed(self, fused=0, scale=0, policy='CAPACITY_AND_WORLD_SIZE', fail=False):
        events = []
        state = {}
        modules = {name: ModuleType(name) for name in (
            'vllm', 'vllm.config', 'vllm_ascend', 'vllm_ascend.ascend_config',
            'vllm_ascend.device', 'vllm_ascend.device.hardware_profile',
            'vllm_ascend.quantization', 'vllm_ascend.quantization.utils')}

        class VllmConfig:
            pass

        @contextmanager
        def current(config):
            state['current'] = config
            events.append('enter')
            try:
                yield
            finally:
                state.pop('current')
                events.append('exit')

        def init(config):
            self.assertIs(type(config), VllmConfig)
            self.assertIs(config, state['current'])
            events.append('init')
            if fail:
                raise RuntimeError('upstream initialization failed')
            state['ascend'] = SimpleNamespace(enable_fused_mc2=fused)
            # Deliberately return None, as supported by older installed APIs.

        def get():
            events.append('get')
            if 'ascend' not in state:
                raise RuntimeError('Ascend config is not initialized')
            return state['ascend']

        def scale_alg():
            self.assertIn('current', state)
            self.assertIn('ascend', state)
            events.append('scale')
            return scale

        modules['vllm.config'].VllmConfig = VllmConfig
        modules['vllm.config'].set_current_vllm_config = current
        config_module = modules['vllm_ascend.ascend_config']
        config_module.__file__ = str(Path(__file__).resolve())
        config_module.init_ascend_config = init
        config_module.get_ascend_config = get
        modules['vllm_ascend'].ascend_config = config_module
        modules['vllm_ascend.device.hardware_profile'].get_current_hardware_profile = (
            lambda: SimpleNamespace(moe_comm_policy=SimpleNamespace(name=policy)))
        modules['vllm_ascend.quantization.utils'].get_dynamic_mx_quant_scale_alg = scale_alg
        with patch.dict(sys.modules, modules):
            yield events, state

    def test_initialization_before_reads_and_context_lifetime(self):
        with self.installed() as (events, state):
            with native_replay_runtime() as report:
                self.assertEqual(events, ['enter', 'init', 'get', 'scale'])
                self.assertIn('current', state)
                self.assertEqual(report['dynamic_mx_quant_scale_alg'], 0)
                self.assertEqual(len(report['ascend_config_sha256']), 64)
            self.assertNotIn('current', state)
            self.assertEqual(events[-1], 'exit')

    def test_contract_guards_are_not_bypassed(self):
        for kwargs in ({'fused': 1}, {'scale': 1}, {'policy': 'OTHER'}):
            with self.subTest(**kwargs), self.installed(**kwargs) as (events, state):
                with self.assertRaises(RuntimeError):
                    with native_replay_runtime():
                        self.fail('invalid contract reached replay')
                self.assertEqual(events[-1], 'exit')
                self.assertNotIn('current', state)

    def test_factory_error_is_not_swallowed(self):
        with self.installed(fail=True) as (events, state):
            with self.assertRaisesRegex(RuntimeError, 'upstream initialization failed'):
                with native_replay_runtime():
                    self.fail('failed factory reached replay')
            self.assertEqual(events, ['enter', 'init', 'exit'])


if __name__ == '__main__':
    result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(RuntimeTest))
    if not result.wasSuccessful():
        raise SystemExit(1)
    print('NATIVE_RUNTIME_LIFETIME_CPU_PASS (test doubles; no installed vLLM or NPU execution)')
