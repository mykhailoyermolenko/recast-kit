"""Semantic masks, lossless video I/O and a lazy official SAM3 tracker adapter."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageFilter

from .config import SUBJECT_RGB


def semantic_frame(foreground, *, reference=False):
    fg = np.asarray(foreground, dtype=bool)
    frame = np.full((*fg.shape, 3), 0 if reference else 255, dtype=np.uint8)
    frame[fg] = SUBJECT_RGB
    return frame


def reference_inputs(source: Path, case: Path, target):
    case = Path(case); case.mkdir(parents=True, exist_ok=True)
    im = Image.open(source).convert('RGBA')
    alpha = im.getchannel('A')
    if alpha.getextrema()[0] >= 128:
        raise ValueError('Reference needs a real transparent background or an explicit person alpha mask')
    width, height = target
    ratio = min(width / im.width, height / im.height)
    shape = (max(1, round(im.width * ratio)), max(1, round(im.height * ratio)))
    im = im.resize(shape, Image.Resampling.LANCZOS)
    padded = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    padded.paste(im, ((width - im.width)//2, (height - im.height)//2))
    rgb = Image.new('RGB', padded.size, 'black')
    rgb.paste(padded, mask=padded.getchannel('A'))
    fg = np.asarray(padded.getchannel('A')) >= 96
    if fg.sum() < width * height * 0.01:
        raise ValueError('Reference foreground is empty or too small')
    rgb.save(case / 'ref.png')
    Image.fromarray(semantic_frame(fg, reference=True)).save(case / 'ref_mask.png')


def union_alpha(source, generated, *, occlusion=None, feather=1.5, expand=3):
    source = np.asarray(source, dtype=bool)
    generated = np.asarray(generated, dtype=bool)
    if source.shape != generated.shape:
        raise ValueError('source/generated matte shape mismatch')
    matte = Image.fromarray(((source | generated) * 255).astype(np.uint8))
    if expand:
        matte = matte.filter(ImageFilter.MaxFilter(2 * expand + 1))
    if feather:
        matte = matte.filter(ImageFilter.GaussianBlur(feather))
    alpha = np.asarray(matte, dtype=np.float32) / 255.
    if occlusion is not None:
        occlusion = np.asarray(occlusion, dtype=bool)
        if occlusion.shape != source.shape:
            raise ValueError('occlusion matte shape mismatch')
        alpha[occlusion] = 0.
    return alpha


def write_rgb_video(path: Path, frames, width, height, *, fps=16, lossless=True):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    codec = ['-c:v', 'libx264rgb', '-crf', '0', '-pix_fmt', 'rgb24'] if lossless else [
        '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p']
    command = ['ffmpeg', '-y', '-v', 'error', '-threads', '2', '-f', 'rawvideo',
               '-pix_fmt', 'rgb24', '-s:v', f'{width}x{height}', '-r', str(fps),
               '-i', 'pipe:0', '-an', *codec, '-threads', '2', str(path)]
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
        try:
            for frame in frames:
                frame = np.asarray(frame, dtype=np.uint8)
                if frame.shape != (height, width, 3):
                    raise ValueError(f'RGB video frame has wrong shape: {frame.shape}')
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            if proc.wait() != 0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode(errors='replace'))
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            raise
        finally:
            if not proc.stdin.closed:
                proc.stdin.close()


def read_rgb_video(path: Path, width, height, *, fps=None):
    filters = ['setpts=PTS-STARTPTS']
    if fps is not None:
        filters.append(f'fps={fps}:round=near:start_time=0')
    filters.append(f'scale={width}:{height}:flags=neighbor')
    command = ['ffmpeg', '-v', 'error', '-threads', '2', '-i', str(path), '-map', '0:v:0',
               '-vf', ','.join(filters), '-f', 'rawvideo',
               '-pix_fmt', 'rgb24', '-threads', '2', 'pipe:1']
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        try:
            size = width * height * 3
            while True:
                raw = proc.stdout.read(size)
                if not raw:
                    break
                if len(raw) != size:
                    raise RuntimeError('Truncated RGB video frame')
                yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            if proc.wait() != 0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode(errors='replace'))
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
            proc.wait()


class SamTracker:
    """One SAM3 predictor, fixed palette; no mask-color randomness across cases."""

    def __init__(self, pose_repo: Path, checkpoint: Path):
        from ultralytics.models.sam import SAM3VideoSemanticPredictor
        pose_repo = Path(pose_repo).resolve()
        if str(pose_repo) not in sys.path:
            sys.path.insert(0, str(pose_repo))
        from TrackSam3.track import get_mask_from_video
        self._extract = get_mask_from_video
        self.predictor = SAM3VideoSemanticPredictor(overrides={
            'conf': 0.25, 'task': 'segment', 'mode': 'predict', 'imgsz': 640,
            'model': str(checkpoint), 'half': True, 'save': False, 'verbose': False,
        }, new_det_thresh=1.0)

    def segment(self, video: Path):
        # WAN leaves decord's thread-local bridge on torch, but TrackSam3 calls
        # native decord frame.asnumpy().  Pinned decord 0.6.0 has no public
        # native scope; its private context restores the previous bridge even
        # when segmentation raises.  Imported lazily to avoid an eager decord dependency.
        from decord.bridge import _BridgeScope
        with _BridgeScope('native'):
            masks, _ = self._extract(str(video), self.predictor, max_targets=1,
                                     sort_by='area', fixed_colors=[SUBJECT_RGB[::-1]], text=['person'])
        if len(masks) != 1:
            raise RuntimeError(f'Expected one dominant subject in {video}; inspect/override its matte')
        result = np.asarray(masks[0], dtype=bool)
        if result.ndim != 3 or len(result) == 0 or np.any(result.sum(axis=(1, 2)) == 0):
            raise RuntimeError(f'Empty subject track in {video}; mask needs review')
        return result

    def close(self):
        self.predictor = None
        import gc
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
