"""Native-pixel 8x8 block texture probe for real-phone capture band comparison.

Methodology adapted from the MIT-licensed ``phone_texture_probe.py`` in
``konradre/video-production-skills`` (see NOTICE): samples native centre crops
without downscaling across five timestamps and measures:

- ``dead_flat_pct``: share of 8x8 blocks with zero variance (encoder-flattened)
- ``noise_floor``: median block std of the flattest 20% of 8x8 blocks
- ``median_block_sd``: median block std across the entire crop
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

DEFAULT_REAL_PHONE_BAND = {
    'noise_floor_min': 0.0,
    'noise_floor_max': 0.76,
    'typical_noise_floor_low': 0.43,
    'typical_noise_floor_high': 0.76,
    'dead_flat_pct_min': 1.4,
    'dead_flat_pct_max': 59.1,
    'median_block_sd_low': 0.72,
    'median_block_sd_high': 4.33,
    'notes': (
        'Empirical band measured on genuine smartphone exports (iPhone & Android H.264). '
        'Texture bands are content-dependent; compare matched scenes or supply your own '
        'reference phone clips via --reference-band.'
    ),
}


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True)


def probe_dims(path: str | Path) -> tuple[int, int, float]:
    proc = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=width,height:format=duration', '-of', 'json', str(path)],
        capture_output=True, text=True,
    )
    js = json.loads(proc.stdout or '{}')
    st = (js.get('streams') or [{}])[0]
    width = int(st.get('width', 0) or 0)
    height = int(st.get('height', 0) or 0)
    duration = float((js.get('format') or {}).get('duration', 0) or 0)
    return width, height, duration


def sample_crops(
    path: str | Path,
    crop: int = 640,
    at: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9),
) -> tuple[list[np.ndarray], tuple[int, int, float]]:
    """Decode native centre grayscale crops at fractional timestamps without resampling."""
    width, height, duration = probe_dims(path)
    if not width or not height or duration <= 0:
        return [], (width, height, duration)
    side = min(crop, width, height)
    side -= side % 2
    if side < 8:
        return [], (width, height, duration)
    out: list[np.ndarray] = []
    for frac in at:
        ts = max(0.0, min(duration * frac, max(duration - 0.05, 0.0)))
        proc = _run([
            'ffmpeg', '-v', 'error', '-ss', f'{ts:.3f}', '-i', str(path),
            '-frames:v', '1',
            '-vf', f'crop={side}:{side}:(iw-{side})/2:(ih-{side})/2,format=gray',
            '-f', 'rawvideo', '-pix_fmt', 'gray', '-',
        ])
        arr = np.frombuffer(proc.stdout, dtype=np.uint8)
        if arr.size == side * side:
            out.append(arr.reshape(side, side).astype(np.float32))
    return out, (width, height, duration)


def block_stats(frame: np.ndarray) -> tuple[float, float, float]:
    """Return (dead_flat_pct, noise_floor, median_block_sd) for one 2D float32 luma frame."""
    h, w = frame.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    blocks = frame[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    sd = blocks.std(axis=1)
    dead = float((sd == 0).mean() * 100.0)
    flat = np.sort(sd)[:max(1, int(len(sd) * 0.2))]
    return dead, float(np.median(flat)), float(np.median(sd))


def measure(
    path: str | Path,
    crop: int = 640,
    at: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9),
) -> dict | None:
    """Measure mean and min-max texture band statistics across sampled native crops."""
    crops, (width, height, duration) = sample_crops(path, crop=crop, at=at)
    if not crops:
        return None
    samples = [block_stats(f) for f in crops]
    cols = ('dead_flat_pct', 'noise_floor', 'median_block_sd')
    result: dict = {
        'file': str(path),
        'width': width,
        'height': height,
        'duration_s': round(duration, 3),
        'frames': len(crops),
        'crop': int(crops[0].shape[0]),
    }
    for idx, key in enumerate(cols):
        vals = [row[idx] for row in samples]
        result[key] = round(float(np.mean(vals)), 3)
        result[f'{key}_min'] = round(float(min(vals)), 3)
        result[f'{key}_max'] = round(float(max(vals)), 3)
    return result
