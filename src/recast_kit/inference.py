"""Persistent single-GPU adapter over the pinned official WAN implementation."""
from copy import deepcopy
import gc
import importlib.util
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from .config import RenderSettings, WAN_COMMIT


def _probe(path):
    from .media import probe_video
    return probe_video(path)


def choose_offload(vram_gb):
    return vram_gb < 70


def inference_arguments(case: Path, output: Path, target, settings: RenderSettings):
    return SimpleNamespace(target_w=target[0], target_h=target[1],
        sample_steps=settings.steps, sample_guide_scale=settings.guidance,
        sample_shift=settings.shift, sample_solver='unipc', segment_len=settings.segment_len,
        segment_overlap=settings.overlap, offload_model=settings.offload,
        base_seed=settings.seed, replace_flag=True, save_file=str(output),
        save_dir=str(Path(output).parent), ring_size=1)


def verify_case(case: Path):
    case = Path(case)
    for name in ('ref.png', 'ref_mask.png', 'rendered_v2.mp4', 'replace_mask.mp4', 'prompt.txt'):
        if not (case / name).is_file():
            raise FileNotFoundError(case / name)
    source = _probe(case / 'rendered_v2.mp4')
    mask = _probe(case / 'replace_mask.mp4')
    if source['frames'] != mask['frames']:
        raise ValueError('source/mask frame counts differ')
    if (source['width'], source['height']) != (mask['width'], mask['height']):
        raise ValueError('source/mask geometry differs')
    if abs(source['fps'] - mask['fps']) > 0.001:
        raise ValueError('source/mask frame rates differ')
    return source


class OfficialEngine:
    """No CUDA imports until construction, no reload between jobs in a batch."""

    def __init__(self, repo: Path, paths, settings: RenderSettings):
        self.repo = Path(repo).resolve()
        commit = subprocess.check_output(['git', '-C', str(self.repo), 'rev-parse', 'HEAD'], text=True).strip()
        if commit != WAN_COMMIT:
            raise RuntimeError(f'WAN source pin mismatch: {commit}')
        from .runtime import apply_upstream_compatibility_patch
        apply_upstream_compatibility_patch(self.repo)
        required_paths = ('ckpt_dir', 'scail_path', 'lora_path') if settings.fast_lora else ('ckpt_dir', 'scail_path')
        for key in required_paths:
            if not Path(paths[key]).exists():
                raise FileNotFoundError(paths[key])
        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))
        import torch
        import wan
        from wan.configs import SCAIL_CONFIGS, SCAIL_CONFIG_PATHS
        if not Path(wan.__file__).resolve().is_relative_to(self.repo):
            raise RuntimeError('Another WAN install is imported; restart this notebook kernel')
        if not torch.cuda.is_available():
            raise RuntimeError('A CUDA Colab runtime is required for official SCAIL-2 inference')
        self.settings = settings
        self.cfg = deepcopy(SCAIL_CONFIGS['SCAIL-14B'])
        self.cfg.sample_fps = settings.fps
        spec = importlib.util.spec_from_file_location('_recast_kit_upstream_generate', self.repo / 'generate.py')
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        self._generate_video = upstream.generate_video
        started = time.perf_counter()
        config_path = (self.repo / SCAIL_CONFIG_PATHS['SCAIL-14B']).resolve()
        # The pinned constructor fuses LoRA while the transformer is still on
        # CPU.  A resident model should instead fuse after init_on_cpu=False has
        # placed it on CUDA; offloaded runs keep the upstream constructor path.
        constructor_lora = (str(paths['lora_path'])
                            if settings.fast_lora and settings.offload else None)
        self.pipeline = wan.SCAIL2Pipeline(config=self.cfg,
            checkpoint_dir=str(paths['ckpt_dir']), scail_safetensors_path=str(paths['scail_path']),
            scail_config_path=str(config_path), device_id=0, rank=0,
            t5_fsdp=False, dit_fsdp=False, use_usp=False,
            # Upstream leaves the transformer on CPU when init_on_cpu=True.
            # pipeline.generate only stages it onto CUDA inside sample_func
            # when offload_model is true, so a resident setting must initialize
            # the transformer on CUDA.  Tie placement to the actual runtime
            # offload choice rather than the upstream CPU-init default.
            init_on_cpu=settings.offload,
            t5_cpu=settings.t5_cpu, lora_path=constructor_lora,
            lora_alpha=settings.lora_alpha)
        if settings.fast_lora and not settings.offload:
            # Load suffix only: the pinned patched fusion computes matmul before
            # .to(param.device), so passing CPU adapter tensors would still
            # perform a CPU matmul even when the model parameters are on CUDA.
            from safetensors.torch import load_file
            from wan.utils.lora import fuse_lora_with_diff_b
            lora_state = load_file(str(paths['lora_path']), device='cuda:0')
            try:
                fuse_lora_with_diff_b(self.pipeline.model, lora_state,
                                      alpha=settings.lora_alpha)
            finally:
                del lora_state
        # Include all asynchronous CUDA work, including resident LoRA fusion,
        # in the reported cold-load time.
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - started
        self.lora_fusion_device = ('cuda' if settings.fast_lora and not settings.offload
                                   else 'cpu' if settings.fast_lora else 'none')
        self.device = torch.device('cuda:0')

    def render(self, case: Path, output: Path, target):
        info = verify_case(case)
        if (info['width'], info['height']) != tuple(target):
            raise ValueError('prepared video does not match requested target resolution')
        if abs(info['fps'] - self.settings.fps) > 0.001:
            raise ValueError('prepared video fps does not match output fps; refusing speed change')
        output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
        args = inference_arguments(case, output, target, self.settings)
        prompt = (Path(case) / 'prompt.txt').read_text(encoding='utf-8')
        import torch
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            self._generate_video(self.pipeline, prompt, str(Path(case) / 'ref.png'),
                str(Path(case) / 'ref_mask.png'), str(Path(case) / 'rendered_v2.mp4'),
                str(Path(case) / 'replace_mask.mp4'), args, self.device, 0, self.cfg,
                None, True, {})
        torch.cuda.synchronize()
        return {'generation_seconds': time.perf_counter() - start,
                'peak_allocated_gb': torch.cuda.max_memory_allocated() / 2**30,
                'peak_reserved_gb': torch.cuda.max_memory_reserved() / 2**30,
                'model_load_seconds': self.load_seconds,
                'lora_fusion_device': self.lora_fusion_device}

    def close(self):
        self.pipeline = None
        gc.collect()
        import torch
        torch.cuda.empty_cache()
