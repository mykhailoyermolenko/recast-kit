from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from recast_kit.config import RenderSettings, WAN_COMMIT
from recast_kit.inference import (
    OfficialEngine,
    choose_offload,
    inference_arguments,
    verify_case,
)


class InferenceTests(unittest.TestCase):
    def test_argument_contract_uses_portrait_and_native_16_fps(self):
        args = inference_arguments(Path('/tmp/case'), Path('/tmp/render.mp4'), (512, 896), RenderSettings())
        self.assertEqual((args.target_w, args.target_h), (512, 896))
        self.assertTrue(args.replace_flag)
        self.assertEqual((args.sample_steps, args.sample_guide_scale, args.sample_shift), (8, 1., 1.))
        self.assertEqual((args.segment_len, args.segment_overlap), (81, 5))

    def test_missing_masks_rejected_before_importing_cuda_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                verify_case(Path(tmp))

    def test_mismatched_source_mask_frame_counts_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            for name in ('ref.png', 'ref_mask.png', 'rendered_v2.mp4', 'replace_mask.mp4', 'prompt.txt'):
                (case / name).write_bytes(b'x')
            with patch('recast_kit.inference._probe', side_effect=[
                {'frames': 233, 'width': 512, 'height': 896, 'fps': 16},
                {'frames': 232, 'width': 512, 'height': 896, 'fps': 16}]):
                with self.assertRaisesRegex(ValueError, 'frame'):
                    verify_case(case)

    def test_small_gpu_does_not_disable_offloading(self):
        self.assertTrue(choose_offload(40))
        self.assertFalse(choose_offload(80))



class EnginePlacementTests(unittest.TestCase):
    def test_init_on_cpu_follows_offload_for_upstream_sampler(self):
        # Upstream only moves the transformer inside sample_func when
        # offload_model is true.  A resident model (offload=False) must
        # therefore be initialized directly on CUDA, otherwise the first
        # resident benchmark runs a CPU transformer against CUDA latents.
        for offload, expected in ((False, False), (True, True)):
            with self.subTest(offload=offload), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                repo = root / 'wan source'
                repo.mkdir()
                (repo / 'generate.py').write_text(
                    'def generate_video(*args, **kwargs):\n    pass\n', encoding='utf-8')
                (repo / 'configs').mkdir()
                (repo / 'configs' / 'config-14b.json').write_text('{}', encoding='utf-8')
                ckpt = root / 'checkpoints'
                ckpt.mkdir()
                scail = root / 'SCAIL-2.safetensors'
                scail.write_bytes(b'x')
                lora = root / 'lora.safetensors'
                lora.write_bytes(b'x')

                calls = []

                class FakePipeline:
                    def __init__(self, **kwargs):
                        calls.append(kwargs)

                fake_torch = types.ModuleType('torch')
                fake_torch.cuda = SimpleNamespace(
                    is_available=lambda: True, synchronize=lambda: None)
                fake_torch.device = lambda name: name
                fake_configs = types.ModuleType('wan.configs')
                fake_configs.SCAIL_CONFIGS = {'SCAIL-14B': SimpleNamespace()}
                fake_configs.SCAIL_CONFIG_PATHS = {
                    'SCAIL-14B': 'configs/config-14b.json'}
                fake_wan = types.ModuleType('wan')
                fake_wan.__file__ = str(repo / 'wan' / '__init__.py')
                fake_wan.__path__ = []
                fake_wan.SCAIL2Pipeline = FakePipeline
                fake_wan.configs = fake_configs
                settings = RenderSettings(offload=offload, t5_cpu=not offload, fast_lora=False)
                paths = {'ckpt_dir': str(ckpt), 'scail_path': str(scail),
                         'lora_path': str(lora)}
                modules = {'torch': fake_torch, 'wan': fake_wan,
                           'wan.configs': fake_configs}
                try:
                    with patch.dict(sys.modules, modules), \
                         patch('recast_kit.inference.subprocess.check_output',
                               return_value=WAN_COMMIT + '\n'), \
                         patch('recast_kit.runtime.apply_upstream_compatibility_patch'):
                        OfficialEngine(repo, paths, settings)
                finally:
                    resolved = str(repo.resolve())
                    if resolved in sys.path:
                        sys.path.remove(resolved)

                self.assertIs(calls[0]['init_on_cpu'], expected)


@contextmanager
def engine_fixture(root, settings):
    """Run OfficialEngine with only the external CUDA package boundary faked."""
    root = Path(root)
    repo = root / 'wan source'
    repo.mkdir(parents=True)
    (repo / 'generate.py').write_text(
        'def generate_video(*args, **kwargs):\n    pass\n', encoding='utf-8')
    (repo / 'configs').mkdir()
    (repo / 'configs' / 'config-14b.json').write_text('{}', encoding='utf-8')
    ckpt = root / 'checkpoints'
    ckpt.mkdir()
    scail = root / 'SCAIL-2.safetensors'
    scail.write_bytes(b'x')
    lora = root / 'lora weights.safetensors'
    lora.write_bytes(b'x')

    calls = {'init': [], 'load': [], 'fuse': []}
    order = []

    class FakePipeline:
        def __init__(self, **kwargs):
            calls['init'].append(kwargs)
            order.append('pipeline_init')
            self.model = object()

    def load_file(path, device='cpu'):
        state = {'adapter': object()}
        calls['load'].append({'path': path, 'device': device, 'state': state})
        order.append('load_file')
        return state

    def fuse(model, state, alpha=1.0):
        calls['fuse'].append({'model': model, 'state': state, 'alpha': alpha})
        order.append('fuse_lora')

    def synchronize():
        order.append('cuda_synchronize')

    @contextmanager
    def inference_mode():
        yield

    fake_torch = types.ModuleType('torch')
    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: True,
        synchronize=synchronize,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 1.0,
        max_memory_reserved=lambda: 2.0,
    )
    fake_torch.device = lambda name: name
    fake_torch.inference_mode = inference_mode
    fake_configs = types.ModuleType('wan.configs')
    fake_configs.SCAIL_CONFIGS = {'SCAIL-14B': SimpleNamespace()}
    fake_configs.SCAIL_CONFIG_PATHS = {'SCAIL-14B': 'configs/config-14b.json'}
    fake_wan = types.ModuleType('wan')
    fake_wan.__file__ = str(repo / 'wan' / '__init__.py')
    fake_wan.__path__ = []
    fake_wan.SCAIL2Pipeline = FakePipeline
    fake_wan.configs = fake_configs
    fake_utils = types.ModuleType('wan.utils')
    fake_utils.__path__ = []
    fake_lora = types.ModuleType('wan.utils.lora')
    fake_lora.fuse_lora_with_diff_b = fuse
    fake_utils.lora = fake_lora
    fake_wan.utils = fake_utils
    fake_safetensors = types.ModuleType('safetensors')
    fake_safetensors.__path__ = []
    fake_safetensors_torch = types.ModuleType('safetensors.torch')
    fake_safetensors_torch.load_file = load_file
    fake_safetensors.torch = fake_safetensors_torch
    modules = {
        'torch': fake_torch, 'wan': fake_wan, 'wan.configs': fake_configs,
        'wan.utils': fake_utils, 'wan.utils.lora': fake_lora,
        'safetensors': fake_safetensors, 'safetensors.torch': fake_safetensors_torch,
    }
    paths = {'ckpt_dir': str(ckpt), 'scail_path': str(scail), 'lora_path': str(lora)}
    clock_calls = []
    def perf_counter():
        clock_calls.append(None)
        order.append('clock_start' if len(clock_calls) == 1 else 'clock_end')
        return 100.0 + len(clock_calls)

    try:
        with patch.dict(sys.modules, modules), \
             patch('recast_kit.inference.subprocess.check_output',
                   return_value=WAN_COMMIT + '\n'), \
             patch('recast_kit.runtime.apply_upstream_compatibility_patch'), \
             patch('recast_kit.inference.time.perf_counter',
                   side_effect=perf_counter):
            engine = OfficialEngine(repo, paths, settings)
        yield engine, calls, order, paths, fake_torch
    finally:
        resolved = str(repo.resolve())
        if resolved in sys.path:
            sys.path.remove(resolved)


class EngineLoraTests(unittest.TestCase):
    def test_resident_fast_lora_loads_cuda_dict_and_fuses_directly_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = RenderSettings(offload=False, t5_cpu=False,
                                      fast_lora=True, lora_alpha=0.75)
            with engine_fixture(Path(tmp), settings) as (engine, calls, order, paths, _):
                kwargs = calls['init'][0]
                self.assertIs(kwargs['init_on_cpu'], False)
                self.assertIsNone(kwargs['lora_path'])

                self.assertEqual(order, [
                    'clock_start', 'pipeline_init', 'load_file', 'fuse_lora',
                    'cuda_synchronize', 'clock_end'])
                self.assertEqual(engine.lora_fusion_device, 'cuda')
                self.assertEqual(len(calls['load']), 1)
                self.assertEqual(calls['load'][0]['path'], paths['lora_path'])
                self.assertEqual(calls['load'][0]['device'], 'cuda:0')

                self.assertEqual(len(calls['fuse']), 1)
                fused = calls['fuse'][0]
                self.assertIs(fused['model'], engine.pipeline.model)
                self.assertIs(fused['state'], calls['load'][0]['state'])
                self.assertEqual(fused['alpha'], 0.75)

    def test_offloaded_fast_lora_remains_constructor_fusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = RenderSettings(offload=True, t5_cpu=False,
                                      fast_lora=True, lora_alpha=0.5)
            with engine_fixture(Path(tmp), settings) as (engine, calls, order, paths, _):
                kwargs = calls['init'][0]
                self.assertIs(kwargs['init_on_cpu'], True)
                self.assertEqual(kwargs['lora_path'], paths['lora_path'])
                self.assertEqual(kwargs['lora_alpha'], 0.5)
                self.assertEqual(order, [
                    'clock_start', 'pipeline_init', 'cuda_synchronize', 'clock_end'])
                self.assertEqual(engine.lora_fusion_device, 'cpu')
                self.assertEqual(calls['load'], [])
                self.assertEqual(calls['fuse'], [])

    def test_disabled_fast_lora_never_loads_or_fuses(self):
        for offload in (False, True):
            with self.subTest(offload=offload), tempfile.TemporaryDirectory() as tmp:
                settings = RenderSettings(offload=offload, t5_cpu=not offload,
                                          fast_lora=False)
                with engine_fixture(Path(tmp), settings) as (engine, calls, order, _, _):
                    self.assertIsNone(calls['init'][0]['lora_path'])
                    self.assertEqual(order, [
                        'clock_start', 'pipeline_init', 'cuda_synchronize', 'clock_end'])
                    self.assertEqual(calls['load'], [])
                    self.assertEqual(calls['fuse'], [])
                    self.assertEqual(engine.lora_fusion_device, 'none')

    def test_render_metrics_include_lora_fusion_device(self):
        cases = (
            (False, True, 'cuda'),
            (True, True, 'cpu'),
            (False, False, 'none'),
            (True, False, 'none'),
        )
        for offload, fast_lora, expected in cases:
            with self.subTest(offload=offload, fast_lora=fast_lora), \
                 tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                settings = RenderSettings(offload=offload, t5_cpu=not offload,
                                          fast_lora=fast_lora)
                with engine_fixture(root, settings) as (engine, _, _, _, fake_torch):
                    case = root / 'case'
                    case.mkdir()
                    (case / 'prompt.txt').write_text('prompt', encoding='utf-8')
                    with patch('recast_kit.inference.verify_case', return_value={
                            'width': 512, 'height': 896, 'fps': 16}), \
                         patch.dict(sys.modules, {'torch': fake_torch}):
                        metrics = engine.render(case, root / 'raw.mp4', (512, 896))
                self.assertEqual(metrics['lora_fusion_device'], expected)


if __name__ == '__main__':
    unittest.main()
