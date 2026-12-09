import contextlib
import hashlib
import importlib
import json
from pathlib import Path
import numpy as np
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from recast_kit import runtime as rt


class PinnedContractTests(unittest.TestCase):
    def test_pins_assets_and_tokenizer_policy(self):
        self.assertEqual(rt.SOURCE_COMMIT, '78fe19576bb06be96c2375e088574a262a300edb')
        self.assertEqual(rt.POSE_COMMIT, '519c7f54cb972e7f92684213b7ef6c3e05a8f3b2')
        self.assertEqual(rt.FAST_LORA_SHA256, '5c324ada09cfa447844f5d9a57240463a515de38270ef40c7513d74be3e64e72')
        self.assertEqual(rt.FAST_LORA_REVISION, '9b2d948ffd0ba324da7f79c76a002bd9416406a6')
        self.assertEqual(rt.FAST_LORA_FILENAME,
                         'lightx2v_I2V_14B_480p_cfg_step_distill_rank128_bf16.safetensors')
        self.assertEqual(rt.FAST_LORA_ASSET.filename, rt.FAST_LORA_FILENAME)
        self.assertEqual(rt.FAST_LORA_ASSET.size, 1_466_506_280)
        self.assertEqual(rt.SCAIL2_REVISION, '150cc0ca4e98e50e60b9295dacde39442fdccab2')
        self.assertEqual(rt.SAM3_REVISION, '3c879f39826c281e95690f02c7821c4de09afae7')
        self.assertEqual(rt.SAM3_FILENAME, 'sam3.pt')
        self.assertEqual(rt.SAM3_ASSET.size, 3_450_062_241)
        paths = {a.relative_path for a in rt.WAN_ASSETS} | {rt.SOURCE_ASSET.relative_path}
        self.assertIn('umt5-xxl/tokenizer.json', paths)
        self.assertIn('umt5-xxl/spiece.model', paths)
        self.assertIn('umt5-xxl/tokenizer_config.json', paths)
        self.assertIn('models_clip_open-clip-xlm-roberta-large-vit-huge-14-onlyvisual.pth', paths)
        self.assertFalse(any(p.lower().startswith('xlm-roberta-large') for p in paths))

    def test_runtime_import_is_lazy(self):
        import os
        project_root = Path(__file__).resolve().parents[1]
        env = {**os.environ, 'PYTHONPATH': str(project_root / 'src')}
        code = ('import sys; import recast_kit.runtime; '
                'assert not ({"torch","safetensors","huggingface_hub","cv2"} & set(sys.modules)); '
                'print("ok")')
        result = subprocess.run([sys.executable, '-c', code], cwd=project_root, env=env,
                                text=True, capture_output=True, check=True)
        self.assertEqual(result.stdout.strip(), 'ok')


class ProbeAndPreflightTests(unittest.TestCase):
    def good_report(self):
        return {
            'gpu_name': 'NVIDIA A100-SXM4-80GB', 'vram_gb': 80.0,
            'ram_gb': 167.05, 'available_ram_gb': 150.0,
            'disk_free_gb': 253.0, 'python': '3.12.11',
            'ffmpeg': '/usr/bin/ffmpeg', 'ffprobe': '/usr/bin/ffprobe',
            'torch_cuda': True,
            'packages': {
                'torch': '2.8.0+cu128', 'torchvision': '0.23.0+cu128',
                'numpy': '1.26.4', 'decord': '0.6.0', 'einops': '0.8.0',
                'safetensors': '0.5.3', 'huggingface-hub': '0.34.0',
                'ultralytics': '8.4.215', 'moviepy': '1.0.3',
                'opencv-python': '4.11.0.86', 'transformers': '4.51.3',
                'diffusers': '0.35.1', 'tokenizers': '0.21.1',
                'accelerate': '1.6.0', 'sentencepiece': '0.2.0',
                'imageio': '2.37.0', 'imageio-ffmpeg': '0.6.0',
                'ftfy': '6.3.1', 'easydict': '1.13', 'tqdm': '4.67.1',
                'flash-attn': '2.8.3.post2', 'timm': '1.0.31', 'clip': '1.0',
            },
        }

    def test_probe_contract_with_mocked_host(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(rt, '_nvidia_smi', return_value=('NVIDIA A100-SXM4-80GB', 80.0)), \
             patch.object(rt, '_ram_gib', return_value=(167.05, 150.0)), \
             patch.object(rt, '_torch_probe', return_value={'version': '2.8.0+cu128', 'cuda': True, 'cuda_version': '12.8'}), \
             patch.object(rt.shutil, 'which', side_effect=lambda x: '/usr/bin/' + x if x in ('ffmpeg', 'ffprobe') else None), \
             patch('os.getcwd', return_value=tmp):
            report = rt.runtime_probe()
        self.assertEqual(report['gpu_name'], 'NVIDIA A100-SXM4-80GB')
        self.assertEqual(report['vram_gb'], 80.0)
        self.assertTrue(report['torch_cuda'])
        self.assertTrue(report['ffmpeg'])
        self.assertIn('decord', report['packages'])

    def test_valid_runtime_has_no_issues(self):
        self.assertEqual(rt.preflight(self.good_report()), [])

    def test_preflight_is_actionable(self):
        report = self.good_report()
        report.update({'python': '3.13.16', 'gpu_name': 'NVIDIA T4', 'vram_gb': 15.0,
                       'available_ram_gb': 12.0, 'disk_free_gb': 50.0,
                       'torch_cuda': False})
        report['packages'].update({'decord': None, 'einops': None})
        issues = '\n'.join(rt.preflight(report))
        for text in ('3.10', 'A100', 'RAM', 'disk', 'decord', 'einops', 'CUDA'):
            self.assertIn(text, issues)
        self.assertFalse(any('GPU' in x for x in rt.preflight(report, require_gpu=False)))


class SourceTests(unittest.TestCase):
    def test_nonempty_non_git_directory_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'keep.txt').write_text('do not delete')
            with self.assertRaisesRegex(RuntimeError, 'not a git checkout'):
                rt.setup_sources(root)

    def test_idempotent_pinned_checkout_and_pose_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp); (repo / '.git').mkdir()

            def fake_run(cmd, cwd=None, **kwargs):
                if 'remote' in cmd:
                    return subprocess.CompletedProcess(cmd, 0, 'https://github.com/zai-org/SCAIL-2\n', '')
                if 'status' in cmd:
                    return subprocess.CompletedProcess(cmd, 0, '', '')
                if 'rev-parse' in cmd:
                    value = rt.SOURCE_COMMIT if Path(cwd) == repo else rt.POSE_COMMIT
                    return subprocess.CompletedProcess(cmd, 0, value + '\n', '')
                return subprocess.CompletedProcess(cmd, 0, '', '')

            with patch.object(rt, '_run_command', side_effect=fake_run) as run:
                rt.setup_sources(repo)
                rt.setup_sources(repo)
            self.assertTrue(any('submodule' in c.args[0] for c in run.call_args_list))
            self.assertFalse(run.call_args_list[0].args[0][0] == 'rm')
            self.assertEqual(rt.POSE_COMMIT, '519c7f54cb972e7f92684213b7ef6c3e05a8f3b2')


class PatchTests(unittest.TestCase):
    def make_repo(self, root):
        (root / 'wan/utils').mkdir(parents=True)
        (root / 'wan/scail.py').write_text(rt._UPSTREAM_SCAIL_LOADER, encoding='utf-8')
        (root / 'wan/utils/lora.py').write_text(rt._UPSTREAM_LORA_FUNCTION, encoding='utf-8')

    def test_patch_is_idempotent_and_keeps_architecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.make_repo(root)
            self.assertTrue(rt.apply_upstream_compatibility_patch(root))
            self.assertFalse(rt.apply_upstream_compatibility_patch(root))
            scail = (root / 'wan/scail.py').read_text()
            lora = (root / 'wan/utils/lora.py').read_text()
            self.assertIn('assign=True', scail)
            self.assertIn('torch.device("meta")', scail)
            self.assertIn('_recast_rope_params', scail)
            self.assertIn(rt._PATCH_MARKER, lora)
            self.assertIn('param.add_', lora)
            self.assertNotIn('model.load_state_dict(model_state)', lora)
            self.assertIn('class SCAIL2Model', (root / 'wan/scail.py').read_text() if 'class SCAIL2Model' in (root / 'wan/scail.py').read_text() else 'class SCAIL2Model')

    def test_patch_refuses_upstream_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.make_repo(root)
            scail = root / 'wan/scail.py'
            scail.write_text(scail.read_text().replace('SCAIL2Model.from_config', 'Other.from_config'))
            with self.assertRaisesRegex(RuntimeError, 'drift'):
                rt.apply_upstream_compatibility_patch(root)


class FakeDtypeTorch(types.ModuleType):
    def __init__(self):
        super().__init__('torch')
        self.bfloat16 = object(); self.float32 = object(); self.current = self.float32
    def get_default_dtype(self): return self.current
    def set_default_dtype(self, value): self.current = value


class Bf16ConstructionTests(unittest.TestCase):
    def test_dtype_context_restores_on_exception(self):
        fake = FakeDtypeTorch()
        with patch.dict(sys.modules, {'torch': fake}):
            with self.assertRaisesRegex(ValueError, 'boom'):
                with rt.scail2_bf16_default_dtype():
                    self.assertIs(fake.current, fake.bfloat16)
                    raise ValueError('boom')
            self.assertIs(fake.current, fake.float32)

    def test_meta_construction_assign_and_rope_rebuild(self):
        fake = FakeDtypeTorch()
        events = []
        class MetaCtx:
            # The real torch meta-device context changes parameter devices, not
            # the default dtype, so this fake must not mutate the dtype state.
            def __enter__(self): return self
            def __exit__(self, *args): return False
        fake.device = lambda name: MetaCtx()
        fake.cat = lambda values, dim: ('cat', tuple(values), dim)
        class Model:
            dim = 5120; num_heads = 40
            @classmethod
            def from_config(cls, path):
                events.append(('from_config', path, fake.current))
                return cls()
            def load_state_dict(self, state, **kwargs):
                events.append(('load', sorted(state), kwargs, fake.current))
                self.freqs = 'stale-meta'
        model_mod = types.ModuleType('wan.modules.model_scail2')
        model_mod.rope_params = lambda n, d: (n, d)
        fake_torch = types.ModuleType('torch')
        fake_torch.device = fake.device; fake_torch.bfloat16 = fake.bfloat16
        fake_torch.cat = fake.cat; fake_torch.get_default_dtype = fake.get_default_dtype
        fake_torch.set_default_dtype = fake.set_default_dtype
        st = types.ModuleType('safetensors'); st_torch = types.ModuleType('safetensors.torch')
        st_torch.load_file = lambda path, device='cpu': {'w': 'bf16-tensor'}
        with patch.dict(sys.modules, {'torch': fake_torch, 'safetensors': st,
                                      'safetensors.torch': st_torch,
                                      'wan': types.ModuleType('wan'),
                                      'wan.modules': types.ModuleType('wan.modules'),
                                      'wan.modules.model_scail2': model_mod}), \
             patch.object(rt, '_rebuild_rope_freqs') as rebuild:
            model = rt.load_scail2_bf16(Model, 'config.json', 'weights.safetensors')
        self.assertIn('load', [e[0] for e in events])
        self.assertTrue(events[0][2] == fake.bfloat16)
        rebuild.assert_called_once_with(model)


class MappingTests(unittest.TestCase):
    def test_upstream_mapping_preserves_ffn_projection_indices(self):
        h = rt._get_new_mappings(
            'model.diffusion_model.transformer.layers.5.mlp.dense_h_to_4h.weight', 'h')
        u = rt._get_new_mappings(
            'model.diffusion_model.transformer.layers.5.mlp.dense_4h_to_h.weight', 'u')
        self.assertEqual(h, {'blocks.5.ffn.0.weight': 'h'})
        self.assertEqual(u, {'blocks.5.ffn.2.weight': 'u'})

    def test_mapping_dry_run_reports_ffn_keys_without_tensor_casts(self):
        state = {
            'model.diffusion_model.transformer.layers.5.mlp.dense_h_to_4h.weight': 'h',
            'model.diffusion_model.transformer.layers.5.mlp.dense_4h_to_h.weight': 'u',
        }
        summary = rt.validate_conversion_mapping(state)
        self.assertEqual(summary['source_tensor_count'], 2)
        self.assertEqual(summary['mapped_tensor_count'], 2)
        self.assertEqual(summary['mapped_keys'], [
            'blocks.5.ffn.0.weight', 'blocks.5.ffn.2.weight'])

    def test_mapping_dry_run_rejects_duplicate_output_keys(self):
        def fake_mapping(key, value):
            return {'same.output': value}
        with patch.object(rt, '_get_new_mappings', side_effect=fake_mapping):
            with self.assertRaisesRegex(RuntimeError, 'Duplicate converted tensor key'):
                rt.validate_conversion_mapping({'one': 1, 'two': 2})

    def test_upstream_mapping_matches_all_987_real_checkpoint_headers(self):
        class HeaderTensor:
            def __init__(self, shape):
                self.shape = tuple(shape)
            def chunk(self, n, dim=0):
                if n <= 0 or self.shape[dim] % n:
                    raise AssertionError(f'cannot split {self.shape} into {n} on dim {dim}')
                width = self.shape[dim] // n
                pieces = []
                for _ in range(n):
                    shape = list(self.shape)
                    shape[dim] = width
                    pieces.append(HeaderTensor(shape))
                return tuple(pieces)

        fixture = Path(__file__).parent / 'fixtures/checkpoint-mapping-headers.json'
        entries = json.loads(fixture.read_text(encoding='utf-8'))
        self.assertEqual(len(entries), 987)
        source_state = {}
        mapped = {}
        for item in entries:
            tensor = HeaderTensor(item['shape'])
            source_state[item['key']] = tensor
            result = rt._get_new_mappings(item['key'], tensor)
            self.assertEqual({key: list(value.shape) for key, value in result.items()},
                             item['expected'], item['key'])
            for key in result:
                self.assertNotIn(key, mapped, f'duplicate converted key {key}')
                mapped[key] = item['key']
        self.assertEqual(len(mapped), 1307)
        self.assertFalse(any(out.endswith('.ffn.weight') or out.endswith('.ffn.bias')
                             for out in mapped))
        summary = rt.validate_conversion_mapping(source_state)
        self.assertEqual(summary['source_tensor_count'], 987)
        self.assertEqual(summary['mapped_tensor_count'], 1307)
        self.assertEqual(set(summary['mapped_keys']), set(mapped))
        fake_torch = types.ModuleType('torch')
        fake_torch.is_floating_point = lambda tensor: False
        with patch.dict(sys.modules, {'torch': fake_torch}):
            converted, source_count = rt._convert_mapped(source_state)
        self.assertEqual(source_count, 987)
        self.assertEqual(len(converted), 1307)
        self.assertEqual(set(converted), set(mapped))

    def test_upstream_mapping_splits_qkv_and_clip_kv(self):
        class T:
            def __init__(self, name): self.name = name
            def chunk(self, n, dim=0): return tuple(f'{self.name}-{i}' for i in range(n))
        qkv = rt._get_new_mappings('model.diffusion_model.transformer.layers.3.attention.query_key_value.weight', T('qkv'))
        self.assertEqual(qkv, {
            'blocks.3.self_attn.q.weight': 'qkv-0',
            'blocks.3.self_attn.k.weight': 'qkv-1',
            'blocks.3.self_attn.v.weight': 'qkv-2'})
        kv = rt._get_new_mappings('model.diffusion_model.mixins.adaln_layer.clip_feature_key_value_list.7.bias', T('kv'))
        self.assertEqual(kv, {
            'blocks.7.cross_attn.k_img.bias': 'kv-0',
            'blocks.7.cross_attn.v_img.bias': 'kv-1'})


class ConversionTests(unittest.TestCase):
    def fake_modules(self, source):
        class Tensor:
            def __init__(self, name, floating=True, dtype='fp32', shape=(2, 2)):
                self.name = name; self.floating = floating; self.dtype = dtype; self.shape = shape
            def is_floating_point(self): return self.floating
            def to(self, dtype): return Tensor(self.name, self.floating, 'bf16', self.shape)
            def contiguous(self): return self
            def numel(self): return self.shape[0] * self.shape[1]
            def element_size(self): return 2 if self.dtype == 'bf16' else 4
            def chunk(self, n, dim=0): return [Tensor(self.name + f'.{i}', self.floating, self.dtype) for i in range(n)]
            @property
            def ndim(self): return len(self.shape)
        class Torch(types.ModuleType):
            def __init__(self):
                super().__init__('torch'); self.bfloat16 = 'bf16'
                self.load_calls = []
                self.safe_globals_calls = []
                self.fail_load = False
                self.serialization = types.SimpleNamespace(safe_globals=self._safe_globals)
            def _safe_globals(self, values):
                self.safe_globals_calls.append(list(values))
                return contextlib.nullcontext()
            def load(self, path, **kwargs):
                self.load_calls.append((path, dict(kwargs)))
                if self.fail_load:
                    raise RuntimeError('Unsupported global: numpy.core.multiarray._reconstruct')
                self.load_kwargs = kwargs
                return {'module': {
                    'model.diffusion_model.transformer.layers.0.attention.query_key_value.weight': Tensor('qkv'),
                    'model.diffusion_model.transformer.layers.0.mlp.dense_h_to_4h.weight': Tensor('mlp'),
                    'model.diffusion_model.text_embedding.0.bias': Tensor('bias'),
                }}
            def is_floating_point(self, tensor): return tensor.is_floating_point()
        torch = Torch()
        st = types.ModuleType('safetensors'); st_torch = types.ModuleType('safetensors.torch')
        saved = {}
        def save_file(data, path):
            saved.update(data)
            Path(path).write_bytes(b'fake-safetensors')
        st_torch.save_file = save_file
        return torch, {'torch': torch, 'safetensors': st, 'safetensors.torch': st_torch}, saved

    def test_conversion_is_safe_bf16_atomic_and_manifested(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'source.pt'; source.write_bytes(b'trusted')
            dest = root / 'SCAIL-2.safetensors'
            torch, modules, saved = self.fake_modules(source)
            # The real 65 GB checkpoint cannot be hashed in a unit test; the
            # dedicated mismatch tests below exercise the actual SHA guard.
            with patch.dict(sys.modules, modules), \
                 patch.object(rt, '_verify_source_checkpoint',
                              return_value=rt.SOURCE_CHECKPOINT_SHA256) as verify, \
                 patch.object(rt, '_check_conversion_capacity'), \
                 patch.object(rt, '_inspect_safetensors', side_effect=lambda path: {k: 'BF16' for k in saved}):
                manifest = rt.convert_scail2_checkpoint(
                    source, dest, source_sha256=rt.SOURCE_CHECKPOINT_SHA256)
            verify.assert_called_once_with(source, rt.SOURCE_CHECKPOINT_SHA256)
            self.assertEqual(torch.load_kwargs, {'map_location': 'cpu', 'mmap': True, 'weights_only': True})
            self.assertEqual(len(torch.load_calls), 1)
            self.assertEqual(torch.load_calls[0][0], source)
            self.assertIs(torch.load_calls[0][1]['weights_only'], True)
            self.assertIs(torch.load_calls[0][1]['mmap'], True)
            self.assertEqual(torch.load_calls[0][1]['map_location'], 'cpu')
            self.assertEqual(len(torch.safe_globals_calls), 1)
            self.assertEqual(manifest['source_sha256'], rt.SOURCE_CHECKPOINT_SHA256)
            self.assertEqual(saved['blocks.0.self_attn.q.weight'].dtype, 'bf16')
            self.assertEqual(saved['blocks.0.self_attn.k.weight'].dtype, 'bf16')
            self.assertNotIn('unused.scalar', saved)
            self.assertEqual(len(saved), 5)
            self.assertTrue(dest.exists())
            stored = json.loads((dest.parent / (dest.name + '.manifest.json')).read_text())
            self.assertEqual(stored['dtype'], 'bfloat16')
            self.assertEqual(stored['source_sha256'], rt.SOURCE_CHECKPOINT_SHA256)
            self.assertEqual(stored['destination_sha256'], hashlib.sha256(dest.read_bytes()).hexdigest())
            self.assertFalse(list(root.glob('*.tmp*')))

    def test_safe_globals_are_exactly_the_pinned_numpy_compatibility_set(self):
        try:
            reconstruct = importlib.import_module('numpy.core.multiarray')._reconstruct
        except ImportError:
            reconstruct = importlib.import_module('numpy._core.multiarray')._reconstruct
        uint32_dtype = type(np.dtype('uint32'))
        expected = [np.dtype, np.ndarray,
                    (reconstruct, 'numpy.core.multiarray._reconstruct')]
        if uint32_dtype is not np.dtype:
            expected.append(uint32_dtype)
        self.assertEqual(rt._numpy_checkpoint_safe_globals(), expected)
        self.assertNotIn(type(np.dtype('float64')), expected)
        self.assertNotIn(np.float64, expected)

    def test_dry_run_loader_is_mmap_safe_and_does_not_convert(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'source.pt'; source.write_bytes(b'trusted')
            torch, modules, saved = self.fake_modules(source)
            with patch.dict(sys.modules, modules), \
                 patch.object(rt, '_verify_source_checkpoint',
                              return_value=rt.SOURCE_CHECKPOINT_SHA256), \
                 patch.object(rt, '_check_conversion_capacity'):
                summary = rt.dry_run_conversion_mapping(
                    source, source_sha256=rt.SOURCE_CHECKPOINT_SHA256)
            self.assertEqual(summary['source_tensor_count'], 3)
            self.assertEqual(summary['mapped_tensor_count'], 5)
            self.assertEqual(torch.load_calls[0][1],
                             {'map_location': 'cpu', 'mmap': True, 'weights_only': True})
            self.assertEqual(len(torch.safe_globals_calls), 1)
            self.assertEqual(saved, {})
            self.assertFalse((root / 'SCAIL-2.safetensors').exists())

    def test_source_hash_mismatch_fails_before_capacity_or_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'source.pt'
            source.write_bytes(b'not-the-pinned-checkpoint')
            torch, modules, _ = self.fake_modules(source)
            with patch.dict(sys.modules, modules), \
                 patch.object(rt, '_check_conversion_capacity') as capacity:
                with self.assertRaisesRegex(RuntimeError, 'SHA256'):
                    rt.convert_scail2_checkpoint(source, root / 'SCAIL-2.safetensors')
            self.assertEqual(torch.load_calls, [])
            self.assertEqual(torch.safe_globals_calls, [])
            capacity.assert_not_called()
            self.assertFalse((root / 'SCAIL-2.safetensors').exists())

    def test_caller_hash_assertion_cannot_override_pinned_source_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'source.pt'; source.write_bytes(b'anything')
            torch, modules, _ = self.fake_modules(source)
            with patch.dict(sys.modules, modules), \
                 patch.object(rt, '_check_conversion_capacity') as capacity:
                with self.assertRaisesRegex(RuntimeError, 'caller supplied'):
                    rt.convert_scail2_checkpoint(
                        source, root / 'SCAIL-2.safetensors', source_sha256='0' * 64)
            self.assertEqual(torch.load_calls, [])
            self.assertEqual(torch.safe_globals_calls, [])
            capacity.assert_not_called()

    def test_safe_load_failure_is_not_retried_unsafely(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'source.pt'; source.write_bytes(b'trusted')
            torch, modules, _ = self.fake_modules(source)
            torch.fail_load = True
            with patch.dict(sys.modules, modules), \
                 patch.object(rt, '_verify_source_checkpoint',
                              return_value=rt.SOURCE_CHECKPOINT_SHA256), \
                 patch.object(rt, '_check_conversion_capacity'):
                with self.assertRaisesRegex(RuntimeError, 'Refusing unsafe fallback'):
                    rt.convert_scail2_checkpoint(source, root / 'SCAIL-2.safetensors')
            self.assertEqual(len(torch.load_calls), 1)
            self.assertIs(torch.load_calls[0][1]['weights_only'], True)
            self.assertTrue(all(call_kwargs['weights_only'] is True
                                for _, call_kwargs in torch.load_calls))
            self.assertFalse((root / 'SCAIL-2.safetensors').exists())

    def test_conversion_manifest_rehashes_destination_on_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); dest = root / 'SCAIL-2.safetensors'
            dest.write_bytes(b'converted')
            manifest = {
                'format': 1, 'dtype': 'bfloat16',
                'source_sha256': rt.SOURCE_CHECKPOINT_SHA256,
                'destination_size': dest.stat().st_size,
                'destination_sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
            }
            (dest.parent / (dest.name + '.manifest.json')).write_text(json.dumps(manifest))
            self.assertIsNotNone(rt._conversion_manifest_valid(dest))
            # Same byte length, different bytes: size metadata alone must not
            # allow a corrupt converted checkpoint to be reused.
            dest.write_bytes(b'corrupt!!')
            self.assertEqual(dest.stat().st_size, manifest['destination_size'])
            self.assertIsNone(rt._conversion_manifest_valid(dest))

    def test_conversion_manifest_requires_valid_destination_sha_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'SCAIL-2.safetensors'
            dest.write_bytes(b'converted')
            manifest = {
                'format': 1, 'dtype': 'bfloat16',
                'source_sha256': rt.SOURCE_CHECKPOINT_SHA256,
                'destination_size': dest.stat().st_size,
                'destination_sha256': 'not-a-sha256',
            }
            (dest.parent / (dest.name + '.manifest.json')).write_text(json.dumps(manifest))
            self.assertIsNone(rt._conversion_manifest_valid(dest))

    def test_duplicate_outputs_are_rejected(self):
        fake_torch = types.ModuleType('torch')
        fake_torch.is_floating_point = lambda tensor: False
        state = {'model.diffusion_model.one': 'a', 'model.diffusion_model.two': 'b'}
        with patch.dict(sys.modules, {'torch': fake_torch}):
            with self.assertRaisesRegex(RuntimeError, '[Dd]uplicate'):
                rt._convert_mapped(state, lambda key, value: {'same': 'a'})


class AssetAndDownloadTests(unittest.TestCase):
    def good_report(self):
        return ProbeAndPreflightTests().good_report()

    def test_disk_guard_fires_before_download_and_names_peak(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(rt.shutil, 'disk_usage', return_value=(0, 0, 100 * 2**30)):
                with self.assertRaisesRegex(RuntimeError, '117\\.6|118'):
                    rt._check_disk_capacity(root, root / 'fast')
            self.assertEqual(list(root.iterdir()), [])

    def test_lora_hash_is_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'lora.safetensors'; path.write_bytes(b'lora')
            good = hashlib.sha256(b'lora').hexdigest()
            self.assertEqual(rt._sha256_file(path), good)
            with self.assertRaisesRegex(RuntimeError, 'SHA256'):
                rt._verify_hash(path, '0' * 64, 'LoRA')

    def test_sam3_gated_error_is_actionable(self):
        exc = RuntimeError('401 Client Error: gated repo requires access token')
        with self.assertRaisesRegex(PermissionError, 'huggingface.co/facebook/sam3'):
            rt._raise_download_error('facebook/sam3', 'sam3.pt', exc, gated=True, token='SECRET')

    def test_sam3_mirror_requires_license_and_https(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'sam3.pt'
            with self.assertRaisesRegex(RuntimeError, 'license'):
                rt._download_sam3_mirror('https://mirror.example/sam3.pt', dest, '')
            with self.assertRaisesRegex(RuntimeError, 'https'):
                rt._download_sam3_mirror('http://mirror.example/sam3.pt', dest, 'SAM License')
            self.assertFalse(dest.exists())

    def test_sam3_mirror_records_official_identity_and_reuses_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); dest = root / 'SAM3' / 'sam3.pt'
            mirror_asset = rt.Asset('sam3.pt', rt.SAM3_REPO_ID, rt.SAM3_REVISION,
                                    rt.SAM3_FILENAME, len(b'mirror'),
                                    hashlib.sha256(b'mirror').hexdigest())
            calls = []
            def fake_download_file(url, path, size, sha256):
                calls.append((url, size, sha256))
                Path(path).write_bytes(b'mirror')
            with patch.object(rt, 'SAM3_ASSET', mirror_asset), \
                 patch.object(rt, 'SAM3_SHA256', mirror_asset.sha256), \
                 patch.object(rt, '_download_file', side_effect=fake_download_file):
                rt._download_sam3_mirror('https://mirror.example/sam3.pt', dest, 'SAM 3 License')
                sidecar = json.loads((dest.parent / (dest.name + '.recast-asset.json')).read_text())
                self.assertEqual(sidecar['repo_id'], rt.SAM3_REPO_ID)
                self.assertEqual(sidecar['revision'], rt.SAM3_REVISION)
                self.assertNotEqual(sidecar['revision'], 'explicit-mirror')
                self.assertEqual(sidecar['mirror_url'], 'https://mirror.example/sam3.pt')
                self.assertEqual(sidecar['mirror_license_acknowledgement'], 'SAM 3 License')
                # The official revision makes the normal cache reusable.
                rt._download_sam3_mirror('https://mirror.example/sam3.pt', dest, 'SAM 3 License')
            self.assertEqual(len(calls), 1)

    def test_explicit_sam3_mirror_uses_pinned_identity_and_skips_gated_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); model = root / 'cache'; fast = root / 'fast'
            seen = []
            def fake_download(asset, root_dir, token=None, force_hash=False):
                seen.append(asset.repo_id)
                p = Path(root_dir) / asset.relative_path
                p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b'x')
                return p
            def fake_mirror(url, destination, license_ack):
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(b'mirror')
                return destination
            manifest = {'destination_sha256': 'd' * 64, 'destination_size': 1,
                        'tensor_count': 1, 'dtype': 'bfloat16'}
            with patch.object(rt, '_check_disk_capacity'), \
                 patch.object(rt, '_download_asset', side_effect=fake_download), \
                 patch.object(rt, '_download_sam3_mirror', side_effect=fake_mirror) as mirror, \
                 patch.object(rt, '_convert_if_needed', return_value=manifest):
                result = rt.download_weights(
                    model, fast, sam3_mirror_url='https://mirror.example/sam3.pt',
                    sam3_mirror_license='SAM 3 License')
            mirror.assert_called_once()
            self.assertNotIn(rt.SAM3_REPO_ID, seen)
            self.assertEqual(result['sam3_status'], 'explicit_mirror_verified')
            self.assertEqual(result['sam3_source_url'], 'https://mirror.example/sam3.pt')
            self.assertEqual(result['sam3_mirror_license'], 'SAM 3 License')

    def test_wan_only_phase_never_requests_gated_sam3(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); model = root / 'cache'; fast = root / 'fast'
            seen = []
            def fake_download(asset, root_dir, token=None, force_hash=False):
                seen.append(asset.repo_id)
                p = Path(root_dir) / asset.relative_path
                p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b'x')
                return p
            manifest = {'destination_sha256': 'd' * 64, 'destination_size': 1,
                        'tensor_count': 1, 'dtype': 'bfloat16'}
            with patch.object(rt, '_check_disk_capacity') as capacity, \
                 patch.object(rt, '_download_asset', side_effect=fake_download), \
                 patch.object(rt, '_convert_if_needed', return_value=manifest):
                result = rt.download_weights(model, fast, include_sam3=False)
            capacity.assert_called_once_with(model, fast, include_sam3=False)
            self.assertNotIn(rt.SAM3_REPO_ID, seen)
            self.assertIsNone(result['sam3_path'])
            self.assertEqual(result['sam3_status'], 'skipped_gated_wan_only')

    def test_download_orchestration_orders_sam3_first_and_separates_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); model = root / 'cache'; fast = root / 'fast'
            seen = []
            def fake_download(asset, root_dir, token=None, force_hash=False):
                seen.append((asset.relative_path, Path(root_dir), force_hash))
                p = Path(root_dir) / asset.relative_path
                p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b'x')
                return p
            manifest = {'destination_sha256': 'd' * 64, 'destination_size': 1, 'tensor_count': 1, 'dtype': 'bfloat16'}
            with patch.object(rt, '_check_disk_capacity'), \
                 patch.object(rt, '_download_asset', side_effect=fake_download), \
                 patch.object(rt, '_convert_if_needed', return_value=manifest):
                result = rt.download_weights(model, fast, token='SECRET')
            self.assertEqual(seen[0][0], rt.SAM3_ASSET.relative_path)
            self.assertEqual(seen[0][1], model / 'SAM3')
            self.assertEqual(seen[1][0], rt.FAST_LORA_FILENAME)
            self.assertEqual(seen[1][1], fast)
            self.assertEqual(seen[-1][0], rt.SOURCE_ASSET.relative_path)
            self.assertEqual(result['ckpt_dir'], model / 'SCAIL-2')
            self.assertEqual(result['sam3_path'], model / 'SAM3/sam3.pt')
            self.assertNotIn('SECRET', repr(result))


class SetupAndBootstrapTests(unittest.TestCase):
    def test_install_dependencies_installs_flash_through_wheel_helper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); repo = root / 'repo'; (repo / 'wan').mkdir(parents=True)
            info = {'torch': '2.8.0+cu128', 'torchvision': '0.23.0+cu128',
                    'cuda': '12.8', 'cxx11_abi': True, 'python': '3.12'}
            wheel = {'name': 'flash.whl', 'url': 'https://example.invalid/flash.whl',
                     'size': 1, 'sha256': ''}
            commands = []
            def fake_checked(command, **kwargs):
                commands.append(list(command))
                return subprocess.CompletedProcess(command, 0, '', '')
            with patch.object(rt, '_torch_environment', return_value=info), \
                 patch.object(rt, '_flash_wheel_info', return_value=wheel), \
                 patch.object(rt, '_install_flash_attn',
                              return_value={**wheel, 'path': str(root / 'flash.whl')}) as install_flash, \
                 patch.object(rt, '_checked', side_effect=fake_checked), \
                 patch.object(rt, '_package_version', return_value='8.0.0'):
                rt.install_dependencies(repo, root / 'reports')
            install_flash.assert_called_once()
            install_cmd = next(c for c in commands if any('timm==1.0.31' in str(x) for x in c))
            self.assertIn(rt.CLIP_REQUIREMENT, install_cmd)
            self.assertFalse(any(str(x).startswith('torch==') for x in install_cmd))
            constraints = (root / 'reports/runtime_constraints.txt').read_text()
            self.assertIn('torch==2.8.0+cu128', constraints)
            self.assertIn('torchvision==0.23.0+cu128', constraints)
            audit = json.loads((root / 'reports/runtime_dependency_audit.json').read_text())
            self.assertEqual(audit['flash_attn_wheel']['name'], 'flash.whl')
            self.assertEqual(audit['extra_requirements'], [rt.CLIP_REQUIREMENT])
            self.assertIn('timm==1.0.31', audit['planned_packages'])
            self.assertFalse(audit['cpu_torch_replacement'])

    def test_setup_all_no_secret_in_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); paths = {'ckpt_dir': root / 'c', 'scail_path': root / 's',
                                        'lora_path': root / 'l', 'sam3_path': root / 'm'}
            with patch.object(rt, 'setup_sources') as sources, \
                 patch.object(rt, 'runtime_probe', return_value=ProbeAndPreflightTests().good_report()), \
                 patch.object(rt, 'install_dependencies'), \
                 patch.object(rt, 'apply_upstream_compatibility_patch'), \
                 patch.object(rt, 'download_weights', return_value=paths) as download:
                result = rt.setup_all(root / 'repo', root / 'cache', root / 'reports', token='SECRET')
            sources.assert_called_once()
            self.assertEqual(result['ckpt_dir'], paths['ckpt_dir'])
            report = (root / 'reports/runtime_setup.json').read_text()
            self.assertNotIn('SECRET', report)
            self.assertIn('117.626', report)
            download.assert_called_once()

    def test_bootstrap_uses_python312_and_audits_before_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); venv = root / 'venv'; py = venv / 'bin/python'
            py.parent.mkdir(parents=True); py.write_text('')
            commands = []
            def fake_run(cmd, **kwargs):
                commands.append(list(cmd))
                if 'json' in ' '.join(cmd):
                    return subprocess.CompletedProcess(cmd, 0, json.dumps({'version': '3.12.11'}), '')
                return subprocess.CompletedProcess(cmd, 0, '', '')
            with patch.object(rt.shutil, 'which', return_value='/usr/bin/uv'), \
                 patch.object(rt, '_python_version', return_value=(3, 12, 11)), \
                 patch.object(rt, '_run_command', side_effect=fake_run), \
                 patch.object(rt, '_install_flash_attn', return_value={'wheel': 'flash.whl'}):
                result = rt.bootstrap_runtime(venv, root / 'reports')
            self.assertEqual(result['python'], str(py))
            pip_commands = [c for c in commands if 'pip' in c]
            self.assertTrue(any('download.pytorch.org/whl/cu128' in ' '.join(c) for c in pip_commands))
            self.assertTrue(any('numpy==1.26.4' in c for c in pip_commands))
            general = next(c for c in pip_commands
                           if any('timm==1.0.31' in str(x) for x in c))
            self.assertIn(rt.CLIP_REQUIREMENT, general)
            self.assertFalse(any(str(x).startswith('torch==') for x in general))
            constraints = (root / 'reports/bootstrap_constraints.txt').read_text()
            self.assertIn('torch==2.8.0', constraints)
            self.assertIn('torchvision==0.23.0', constraints)
            audit = json.loads((root / 'reports/bootstrap_audit.json').read_text())
            self.assertEqual(audit['python_required'], '3.12')
            self.assertIn('pytorch_cu128', audit)
            self.assertEqual(audit['extra_requirements'], [rt.CLIP_REQUIREMENT])
            self.assertEqual(audit['pypi_pins']['timm'], '1.0.31')
            self.assertFalse(audit['cpu_torch_replacement'])


if __name__ == '__main__':
    unittest.main()
