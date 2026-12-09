"""Colab adapter stacks and restart hooks for the pinned official sampler."""
import functools
import importlib.util
import inspect
import os
import tempfile
import textwrap
import time
from collections import OrderedDict
from pathlib import Path
from types import MethodType

import numpy as np
from PIL import Image

from . import runtime
from .inference import OfficialEngine, verify_case
from .jobs import atomic_json
from .masks import read_rgb_video
from .media import sha256_file
from .pipeline_v2 import planned_windows, read_json, settings_for, window_seed

T2V_FILENAME = 'loras/Wan21_T2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors'
T2V_ASSET = runtime.Asset(
    T2V_FILENAME, 'lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill-Lightx2v',
    'f683105866bf9afe574cb2dea6069c7f3d003e54', T2V_FILENAME, 631344264,
    '1c918df9eaa102766d8f99104209ce55fe7a892278a667a63d721c5d1c18efb1',
)
QUALITY_ASSETS = {
    'dpo': runtime._wan('model/bias-aware-dpo-lora.pt', 1227381060,
                        'cf29934c72fee6b24c3a5a82e8a9a4f3f4e93d76d988c9a20fac4e2b19e8fa09'),
    'relight': runtime._wan('model/relighting-lora.pt', 1227381060,
                            '80d338a7969c1b286c8f5c4996b37eb198d0864837fecb6c87c106ca74571a2b'),
}
ADAPTER_ASSETS = {'i2v': runtime.FAST_LORA_ASSET, 't2v': T2V_ASSET, **QUALITY_ASSETS}
T2V_SKIP = {'diffusion_model.patch_embedding.diff':
            'T2V delta has the original Wan input width, unlike SCAIL-2'}
ADAPTER_COUNTS = {'i2v': (488, 285), 't2v': (405, 243), 'dpo': (400, 0), 'relight': (400, 0)}


class ConditioningCache:
    def __init__(self, limit=16):
        self.limit = limit
        self.values = OrderedDict()

    def get(self, kind, key, device, compute):
        cache_key = (kind, key)
        if cache_key not in self.values:
            result = compute()
            self.values[cache_key] = (isinstance(result, list),
                                      [value.cpu() for value in result] if isinstance(result, list)
                                      else [result.cpu()])
            if len(self.values) > self.limit:
                self.values.popitem(last=False)
        self.values.move_to_end(cache_key)
        sequence, values = self.values[cache_key]
        restored = [value.to(device) for value in values]
        return restored if sequence else restored[0]


def instrument_sampler(source):
    """Keep the pinned scheduler and conditioning, adding a seekable window loop."""
    # inspect.getsource includes the method indentation. ast.get_source_segment
    # omits it from the first line alone.
    if source.startswith('def ') and '\n                 input_prompt' in source:
        source = '    ' + source
    source = textwrap.dedent(source)
    edits = [  # the strings below mirror exact pinned source blocks
        (('    pose_video = pose_video.to(self.device)\n'
         '    driving_mask_video = driving_mask_video.to(self.device)\n'),
         '    recast_start, recast_tail, recast_commit, recast_seed, recast_plan, recast_cache, recast_ref = kwargs["recast_windows"]\n'),
        ("    ref_latent = self.vae.encode([rearrange(ori_img, 't c h w -> c t h w')])[0]\n",
         ("    ref_latent = recast_cache('vae', recast_ref, self.device, "
          "lambda: self.vae.encode([rearrange(ori_img, 't c h w -> c t h w')])[0])\n")),
        ('        context = self.text_encoder([input_prompt], self.device)\n',
         ("        context = recast_cache('text', input_prompt, self.device, "
          "lambda: self.text_encoder([input_prompt], self.device))\n")),
        ('        context_null = self.text_encoder([n_prompt], self.device)\n',
         ("        context_null = (context if guide_scale <= 1.0 else recast_cache('text', n_prompt, "
          "self.device, lambda: self.text_encoder([n_prompt], self.device)))\n")),
        ("        context = self.text_encoder([input_prompt], torch.device('cpu'))\n",
         ("        context = recast_cache('text', input_prompt, torch.device('cpu'), "
          "lambda: self.text_encoder([input_prompt], torch.device('cpu')))\n")),
        ("        context_null = self.text_encoder([n_prompt], torch.device('cpu'))\n",
         ("        context_null = (context if guide_scale <= 1.0 else recast_cache('text', n_prompt, "
          "torch.device('cpu'), lambda: self.text_encoder([n_prompt], torch.device('cpu'))))\n")),
        ('    clip_context = self.clip.visual([img[:, None, :, :]])\n',
         ("    clip_context = recast_cache('clip', recast_ref, self.device, "
          "lambda: self.clip.visual([img[:, None, :, :]]))\n")),
        ('    segments = build_segments(num_frames)\n',
         '    segments = recast_plan\n'),
        ('    output_segments = []\n    prev_history_pixel = None',
         '    prev_history_pixel = recast_tail'),
        ('        for seg_idx, (seg_start, seg_end) in enumerate(segments):\n',
         ('        for seg_idx, (seg_start, seg_end) in enumerate(segments):\n'
         '            if seg_idx < recast_start:\n'
         '                continue\n'
         '            seed_g.manual_seed(recast_seed(seed, seg_idx))\n')),
        ('            pose_segment = pose_video[seg_start:seg_end]\n',
         ('            pose_segment = pose_video[seg_start:seg_end].to(self.device, dtype=torch.float32)\n'
         '            pose_segment.sub_(127.5).div_(127.5)\n')),
        ('            driving_mask_segment = driving_mask_video[:, seg_start:seg_end]\n',
         ('            driving_mask_segment = driving_mask_video[:, seg_start:seg_end].to(self.device, dtype=torch.float32)\n'
         '            driving_mask_segment.sub_(127.5).div_(127.5)\n')),
        (('                if seg_idx == 0:\n'
         '                    output_segments.append(segment_video.cpu())\n'
         '                else:\n'
         '                    output_segments.append(segment_video[:, segment_overlap:].cpu())\n'
         '                if seg_idx < len(segments) - 1:\n'
         '                    prev_history_pixel = segment_video[:, -segment_overlap:].contiguous()'),
         ('                recast_commit(seg_idx, segment_video)\n'
         '                prev_history_pixel = segment_video[:, -segment_overlap:].contiguous()')),
        ('    if self.rank == 0:\n        return torch.cat(output_segments, dim=1).to(self.device)\n',
         ''),
    ]
    for before, after in edits:
        if source.count(before) != 1:
            raise RuntimeError(f'RecastKit sampler hooks do not match the pinned WAN source: {before.splitlines()[0]}')
        source = source.replace(before, after)
    return source


@functools.lru_cache(maxsize=64)
def _sha_at_stat(path, size, mtime_ns):
    return sha256_file(Path(path))


def _verified_file(path, expected, label):
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(f'Missing SHA-256 pin for {label}')
    path = Path(path).resolve()
    info = path.stat()
    if _sha_at_stat(str(path), info.st_size, info.st_mtime_ns) != expected:
        raise ValueError(f'{label} checksum mismatch: {path}')
    return path


def stack_identity(paths, stack):
    _verified_file(paths['scail_path'], paths['scail_sha256'], 'BF16 checkpoint')
    from .config import WAN_COMMIT
    hashes = {'wan': WAN_COMMIT, 'base': paths['scail_sha256'],
              'sampler': sha256_file(Path(__file__)), 'adapters': []}
    for asset in runtime.WAN_ASSETS:
        _verified_file(Path(paths['ckpt_dir']) / asset.relative_path, asset.sha256, asset.relative_path)
    for name in stack:
        entry = adapter_entry(paths, name)
        hashes['adapters'].append([name, entry['sha256'], ADAPTER_ASSETS[name].sha256])
    return hashes


def adapter_entry(paths, name):
    if name == 'i2v':
        entry = {'path': paths['lora_path'], 'sha256': runtime.FAST_LORA_SHA256}
    else:
        entry = paths.get('adapters', {}).get(name)
        if entry is None:
            raise ValueError(f'Adapter {name} unavailable. Run modernize adapters first.')
    original = ADAPTER_ASSETS[name]
    if name in QUALITY_ASSETS:
        if entry.get('source_sha256') != original.sha256:
            raise ValueError(f'{name} conversion lacks the pinned source digest')
    elif entry['sha256'] != original.sha256:
        raise ValueError(f'{name} adapter pin mismatch')
    _verified_file(entry['path'], entry['sha256'], name)
    return entry


def _plan_adapter(name, shapes, shapes_model):
    from scripts.adapter_delta_completion import build_completion_plan
    plan = build_completion_plan(shapes, shapes_model, allowed_skips=T2V_SKIP if name == 't2v' else {})
    if (plan['lora_pairs'], len(plan['updates'])) != ADAPTER_COUNTS[name]:
        raise ValueError(f'{name} adapter did not match the expected matrix and direct delta counts')
    return plan


def install_adapters(repo, cache, paths, names, token=None):
    """Fetch public pinned assets and use the official converter for SAT LoRAs."""
    import subprocess

    from .config import WAN_COMMIT
    repo = Path(repo).resolve()
    if subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip() != WAN_COMMIT:
        raise RuntimeError('WAN source pin mismatch before adapter conversion')
    cache = Path(cache)
    result = dict(paths)
    result['adapters'] = dict(paths.get('adapters', {}))
    for name in dict.fromkeys(names):
        if name == 'i2v':
            adapter_entry(paths, 'i2v')
            continue
        asset = ADAPTER_ASSETS[name]
        original = runtime._download_asset(asset, cache / name, token, force_hash=True)
        if name == 't2v':
            result['adapters'][name] = {'path': str(original), 'sha256': asset.sha256}
            continue
        converted = cache / name / f'{name}-bf16.safetensors'
        record = converted.with_suffix('.json')
        try:
            old = read_json(record)
            _verified_file(converted, old['sha256'], name)
            if old['source_sha256'] == asset.sha256:
                result['adapters'][name] = {**old, 'path': str(converted)}
                continue
        except (OSError, KeyError, ValueError):
            pass
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file
        spec = importlib.util.spec_from_file_location('recast_official_lora_converter', repo / 'convert_lora.py')
        converter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(converter)
        with torch.serialization.safe_globals(runtime._numpy_checkpoint_safe_globals()):
            data = torch.load(original, map_location='cpu', weights_only=True)
        for key in ('module', 'state_dict', 'model'):
            if isinstance(data.get(key), dict):
                data = data[key]
                break
        tensors = converter.convert_state_dict(data, dtype=torch.bfloat16)
        with safe_open(paths['scail_path'], framework='pt', device='cpu') as handle:
            shapes_model = {key: handle.get_slice(key).get_shape() for key in handle}
        _plan_adapter(name, {key: tensor.shape for key, tensor in tensors.items()}, shapes_model)
        fd, name_tmp = tempfile.mkstemp(dir=converted.parent, suffix='.safetensors')
        os.close(fd)
        temporary = Path(name_tmp)
        try:
            save_file(tensors, str(temporary))
            item = {'path': str(converted), 'source_sha256': asset.sha256,
                    'sha256': sha256_file(temporary)}
            os.replace(temporary, converted)
            atomic_json(record, item)
            result['adapters'][name] = item
        finally:
            temporary.unlink(missing_ok=True)
        del data, tensors
    for name in names:
        adapter_entry(result, name)
    return result


class WindowEngine(OfficialEngine):
    """One set of weights, with upstream conditioning computed once per job."""

    def __init__(self, repo, paths, profile):
        from scripts.adapter_delta_completion import apply_completion_plan
        if runtime._nvidia_smi()[1] < 70:
            raise RuntimeError('A resident v2 BF16 render requires an 80 GB Colab GPU')
        super().__init__(repo, paths, settings_for(profile))
        self.conditioning_cache = ConditioningCache()
        import torch
        from safetensors.torch import load_file
        from wan.utils.lora import fuse_lora_with_diff_b
        try:
            started = time.perf_counter()
            parameters = dict(self.pipeline.model.named_parameters())
            shapes = {key: value.shape for key, value in parameters.items()}
            device = str(next(iter(parameters.values())).device)
            for name in profile['stack']:
                entry = adapter_entry(paths, name)
                state = load_file(entry['path'], device=device)
                plan = _plan_adapter(name, {key: value.shape for key, value in state.items()}, shapes)
                fuse_lora_with_diff_b(self.pipeline.model, state, alpha=1.)
                apply_completion_plan(plan, parameters, state, alpha=1., no_grad=torch.no_grad)
                del state
            torch.cuda.synchronize()
            self.load_seconds += time.perf_counter() - started
            original = self.pipeline.generate.__func__
            scope = dict(original.__globals__)
            # Source from the verified local WAN commit only.
            compiled = compile(instrument_sampler(inspect.getsource(original)),
                               '<recast-pinned-window-sampler>', 'exec')
            exec(compiled, scope)  # noqa: S102
            self.pipeline.generate = MethodType(scope['generate'], self.pipeline)
        except BaseException:
            self.close()
            raise

    def render_windows(self, case, prepared, profile, skip, tail, commit):
        import torch
        case = Path(case)
        verified = verify_case(case)
        size = tuple(prepared['target'])
        if (verified['width'], verified['height']) != size or abs(verified['fps'] - profile['render_fps']) > .001:
            raise ValueError('Prepared WAN video has unexpected geometry or cadence')
        count = prepared['padded_frames']

        def video(name):
            frames = np.empty((count, size[1], size[0], 3), dtype=np.uint8)
            with_context = read_rgb_video(case / name, *size)
            loaded = 0
            for loaded, frame in enumerate(with_context, start=1):
                if loaded > count:
                    raise ValueError(f'{name} exceeds the prepared timeline')
                frames[loaded - 1] = frame
            if loaded != count:
                raise ValueError(f'{name} is shorter than the prepared timeline')
            return torch.from_numpy(frames).permute(0, 3, 1, 2)

        def image(name):
            with Image.open(case / name) as asset:
                frame = np.array(asset.convert('RGB'))
            if frame.shape[:2] != size[::-1]:
                raise ValueError(f'Unexpected reference geometry: {name}')
            return torch.from_numpy(frame).permute(2, 0, 1).float().sub_(127.5).div_(127.5)

        def report(index, frame_tensor):
            torch.cuda.synchronize()
            pixels = frame_tensor.float().cpu().numpy()
            commit(index, pixels, {
                'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
            })
            torch.cuda.reset_peak_memory_stats()

        references = prepared['additional_refs']
        if tail is not None and (tail.shape != (3, profile['overlap'], size[1], size[0])
                                 or tail.dtype != np.float32 or not np.isfinite(tail).all()):
            raise ValueError('Invalid continuation anchor shape or values')
        def cached(kind, key, device, compute):
            if profile.get('cache_conditioning') and key is not None:
                return self.conditioning_cache.get(kind, key, device, compute)
            return compute()

        plan = [(item.start, item.end) for item in planned_windows(prepared['frames'], profile)]
        reference_key = prepared.get('artifacts', {}).get('ref.png')
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            self.pipeline.generate(
                (case / 'prompt.txt').read_text(encoding='utf-8'), image('ref.png'),
                ref_mask_img=image('ref_mask.png'), pose_video=video('rendered_v2.mp4'),
                driving_mask_video=video('replace_mask.mp4').permute(1, 0, 2, 3),
                replace_flag=True, shift=profile['shift'], sample_solver=profile['solver'],
                segment_len=profile['segment_len'], segment_overlap=profile['overlap'],
                sampling_steps=profile['steps'], guide_scale=profile['guidance'],
                n_prompt=profile.get('negative_prompt'), seed=profile['seed'],
                offload_model=profile['offload'],
                additional_ref_imgs=[image(pair['image']) for pair in references] or None,
                additional_ref_mask_imgs=[image(pair['mask']) for pair in references] or None,
                recast_windows=(skip, torch.from_numpy(tail) if tail is not None else None,
                               report, window_seed, plan, cached, reference_key),
            )
