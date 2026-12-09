"""CPU-only AI video tells analyzer.

Reports per clip:
  - hf_ratio / hf_energy: high-frequency edge share above half-Nyquist (low = soft/upscaled)
  - skin_texture: mean local high-pass magnitude inside the Oklab skin hue band (low = plastic skin)
  - hair_boil: temporal instability of high-frequency hair detail normalized by spatial magnitude
  - banding: share of smooth-gradient pixels sitting on quantized 8-bit steps
  - dead_flat_pct / noise_floor / median_block_sd: native-crop 8x8 real-phone texture band
  - verdict: human-readable diagnosis vs the real-phone capture band
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .probe import DEFAULT_REAL_PHONE_BAND, measure as measure_texture_band

DEFAULT_FACE_BOX = (0.22, 0.78, 0.06, 0.42)
DEFAULT_HAIR_BOX = (0.14, 0.86, 0.02, 0.26)
DEFAULT_WALL_BOX = (0.02, 0.30, 0.05, 0.55)


def _sh(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True)


def _parse_box(raw: str | None, fallback: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    if not raw:
        return fallback
    parts = tuple(float(v.strip()) for v in raw.split(','))
    if len(parts) != 4:
        raise ValueError(f'Expected 4 comma-separated floats x0,x1,y0,y1; got {raw!r}')
    x0, x1, y0, y1 = parts
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f'Normalized box must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1; got {parts}')
    return parts


def probe_video_header(path: str | Path) -> tuple[int, int, float, float, float]:
    p = _sh([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,r_frame_rate:format=duration,bit_rate',
        '-of', 'json', str(path),
    ])
    js = json.loads(p.stdout or '{}')
    st = (js.get('streams') or [{}])[0]
    num, den = (st.get('r_frame_rate') or '0/1').split('/')
    return (
        int(st.get('width') or 0),
        int(st.get('height') or 0),
        float(num) / float(den or 1),
        float((js.get('format') or {}).get('duration') or 0),
        float((js.get('format') or {}).get('bit_rate') or 0) / 1000.0,
    )


def decode_rgb(path: str | Path, width: int, height: int, max_seconds: float | None = None) -> np.ndarray:
    cmd = ['ffmpeg', '-v', 'error']
    if max_seconds is not None and max_seconds > 0:
        cmd += ['-t', f'{max_seconds:.3f}']
    cmd += [
        '-i', str(path),
        '-vf', f'scale={width}:{height}:flags=bicubic',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-',
    ]
    proc = _sh(cmd)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f'Failed to decode video {path}: {proc.stderr.decode("utf-8", "replace")[-240:]}')
    frame_bytes = width * height * 3
    usable = (len(proc.stdout) // frame_bytes) * frame_bytes
    return np.frombuffer(proc.stdout[:usable], np.uint8).reshape(-1, height, width, 3)


def rgb_to_luma(frames: np.ndarray) -> np.ndarray:
    f = frames.astype(np.float32) / 255.0
    return 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]


def _crop_box(arr: np.ndarray, b: tuple[float, float, float, float]) -> np.ndarray:
    h, w = arr.shape[-2:]
    y0, y1 = max(0, int(b[2] * h)), min(h, max(int(b[2] * h) + 2, int(b[3] * h)))
    x0, x1 = max(0, int(b[0] * w)), min(w, max(int(b[0] * w) + 2, int(b[1] * w)))
    return arr[..., y0:y1, x0:x1]


def load_reference_band(path: str | Path) -> dict:
    """Load a custom phone band for the verdict.

    Accepts either a dict of band keys (``noise_floor_max`` and friends, overriding the defaults) or a
    list of per-clip measurements in the format of ``benchmarks/realism/real-phone-band.json``. For a
    list, records with a ``role`` other than ``phone`` are ignored and the band spans the phone clips.
    """
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(data, dict):
        return data
    if not isinstance(data, list):
        raise ValueError(f'{path}: expected a JSON object of band keys or a list of clip measurements')
    phones = [r for r in data if isinstance(r, dict) and r.get('role', 'phone') == 'phone'
              and r.get('noise_floor') is not None]
    if not phones:
        raise ValueError(f'{path}: no phone clip measurements with a noise_floor value')
    floors = [float(r['noise_floor']) for r in phones]
    band = {'noise_floor_min': min(floors), 'noise_floor_max': max(floors)}
    if all(r.get('dead_flat_pct') is not None for r in phones):
        band['dead_flat_pct_min'] = min(float(r.get('dead_flat_pct_min', r['dead_flat_pct'])) for r in phones)
        band['dead_flat_pct_max'] = max(float(r['dead_flat_pct']) for r in phones)
    if all(r.get('median_block_sd') is not None for r in phones):
        band['median_block_sd_low'] = min(float(r['median_block_sd']) for r in phones)
        band['median_block_sd_high'] = max(float(r['median_block_sd']) for r in phones)
    return band


def classify_verdict(result: dict, band: dict | None = None) -> dict:
    """Return a plain-English diagnosis comparing a clip against the real-phone reference band."""
    ref = {**DEFAULT_REAL_PHONE_BAND, **(band or {})}
    flags: list[str] = []
    floor = result.get('noise_floor')
    fps = result.get('fps') or 0.0
    skin_tex = result.get('skin_texture')
    hair_boil = result.get('hair_boil') or 0.0
    hf_ratio = result.get('hf_ratio') or 0.0

    if floor is not None and floor > ref['noise_floor_max']:
        flags.append(
            f"Over-noisy ({floor:.2f} > {ref['noise_floor_max']:.2f} real-phone ceiling — likely artificial grain)"
        )
    if fps and fps < 23.5:
        flags.append(f"Low-FPS cadence tell ({fps:.1f} fps — genuine phone video shoots 24–60 fps)")
    if skin_tex is not None and skin_tex < 0.006:
        flags.append(f"Over-smooth / plastic skin texture ({skin_tex:.4f})")
    if hair_boil > 1.15:
        flags.append(f"Elevated temporal hair shimmer / boil ({hair_boil:.2f})")
    if hf_ratio < 0.03:
        flags.append(f"Very soft / upscaled high-frequency energy ({hf_ratio * 100:.1f}%)")

    if not flags:
        status = 'IN REAL-PHONE BAND'
        summary = 'Texture floor, cadence, and temporal stability fall within the measured smartphone range.'
    elif floor is not None and floor > ref['noise_floor_max']:
        status = 'OVER-NOISY (GRAIN TELL)'
        summary = flags[0]
    elif fps and fps < 23.5:
        status = 'LOW-FPS CADENCE TELL'
        summary = flags[0]
    else:
        status = 'AI TEXTURE / MOTION TELLS'
        summary = flags[0]

    return {'status': status, 'summary': summary, 'flags': flags}


def analyse(
    path: str | Path,
    *,
    face_box: tuple[float, float, float, float] = DEFAULT_FACE_BOX,
    hair_box: tuple[float, float, float, float] = DEFAULT_HAIR_BOX,
    wall_box: tuple[float, float, float, float] = DEFAULT_WALL_BOX,
    max_seconds: float | None = None,
    max_analysis_dim: int = 720,
    reference_band: dict | None = None,
) -> dict:
    """Measure perceptual and statistical AI video tells on CPU."""
    w_src, h_src, fps, dur, kbps = probe_video_header(path)
    if not w_src or not h_src:
        raise ValueError(f'Could not probe video stream dimensions for {path}')

    # Bound decode size for fast CPU analysis on 4K/1080p inputs while preserving aspect ratio.
    scale = min(1.0, max_analysis_dim / max(w_src, h_src))
    width = max(16, int(round(w_src * scale / 2) * 2))
    height = max(16, int(round(h_src * scale / 2) * 2))

    frames = decode_rgb(path, width, height, max_seconds=max_seconds)
    if len(frames) < 2:
        raise ValueError(f'{path}: decoded {len(frames)} frame(s); recast tells needs a video, not a still image')
    luma = rgb_to_luma(frames)
    n = len(luma)
    res: dict = {
        'file': str(path),
        'width': w_src,
        'height': h_src,
        'fps': round(fps, 2),
        'duration': round(dur, 3),
        'bitrate_kbps': round(kbps, 1),
        'frames': n,
    }

    # High-frequency share: gradient magnitude above half-Nyquist
    gx = np.abs(np.diff(luma, axis=2))[:, :-1, :]
    gy = np.abs(np.diff(luma, axis=1))[:, :, :-1]
    grad = gx + gy
    res['hf_ratio'] = round(float((grad > 0.04).mean()), 4)
    res['hf_energy'] = round(float(grad.mean()), 5)

    # Oklab skin mask on the midpoint frame
    mid = frames[n // 2].astype(np.float32) / 255.0
    lin = np.where(mid <= 0.04045, mid / 12.92, ((mid + 0.055) / 1.055) ** 2.4)
    m1 = np.array([
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ], np.float32)
    lms = np.cbrt(np.maximum(lin @ m1.T, 0.0))
    m2 = np.array([
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ], np.float32)
    lab = lms @ m2.T
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    skin = (
        (hue > 30.0) & (hue < 80.0)
        & ((lab[..., 1] ** 2 + lab[..., 2] ** 2) > 0.0004)
        & (lab[..., 0] > 0.45) & (lab[..., 0] < 0.9)
    )
    fm = np.zeros((height, width), bool)
    fm[int(face_box[2] * height):int(face_box[3] * height),
       int(face_box[0] * width):int(face_box[1] * width)] = True
    skin &= fm
    if skin.sum() > 200:
        hp = luma - gaussian_filter(luma, (0, 1.2, 1.2))
        res['skin_texture'] = round(float(np.abs(hp[:, skin]).mean()), 5)
    else:
        res['skin_texture'] = None

    # Hair boil: temporal std of high-pass detail normalized by spatial detail magnitude
    hair = _crop_box(luma, hair_box)
    hp_hair = hair - gaussian_filter(hair, (0, 1.2, 1.2))
    tstd = float(np.mean(np.std(hp_hair, axis=0))) if n > 1 else 0.0
    hair_mag = float(np.mean(np.abs(hp_hair)))
    res['hair_boil'] = round(tstd / max(hair_mag, 1e-6), 4)
    res['hair_detail'] = round(hair_mag, 5)

    # Gradient banding on smooth background patch
    wall = _crop_box(luma, wall_box)
    smooth = np.abs(wall - gaussian_filter(wall, (0, 2.0, 2.0))) < 0.004
    quant = np.round(wall * 255.0)
    step = (quant % 2 == 0)
    res['banding'] = round(float((smooth & step).mean()), 4)

    # Native-crop 8x8 real-phone texture probe (never downscaled)
    tex = measure_texture_band(path)
    if tex is not None:
        res['dead_flat_pct'] = tex['dead_flat_pct']
        res['noise_floor'] = tex['noise_floor']
        res['median_block_sd'] = tex['median_block_sd']
    else:
        res['dead_flat_pct'] = None
        res['noise_floor'] = None
        res['median_block_sd'] = None

    res['verdict'] = classify_verdict(res, band=reference_band)
    return res


def run_cli(args) -> int:
    face = _parse_box(getattr(args, 'face', ''), DEFAULT_FACE_BOX)
    hair = _parse_box(getattr(args, 'hair', ''), DEFAULT_HAIR_BOX)
    wall = _parse_box(getattr(args, 'wall', ''), DEFAULT_WALL_BOX)
    band = None
    if getattr(args, 'reference_band', None):
        band = load_reference_band(args.reference_band)

    rows = [analyse(f, face_box=face, hair_box=hair, wall_box=wall, reference_band=band) for f in args.files]
    hdr = (
        f"{'clip':<28} {'fps':>4} {'hf%':>6} {'skin':>7} {'hair':>6} "
        f"{'band':>6} {'floor':>6} {'kbps':>6}  verdict"
    )
    print(hdr)
    print('-' * len(hdr))
    for r in rows:
        name = Path(r['file']).name[-28:]
        skin = f"{r['skin_texture']:.4f}" if r['skin_texture'] is not None else '   —  '
        floor = f"{r['noise_floor']:.2f}" if r['noise_floor'] is not None else '  —  '
        print(
            f"{name:<28} {r['fps']:>4.0f} {r['hf_ratio'] * 100:>5.1f}% "
            f"{skin:>7} {r['hair_boil']:>6.2f} {r['banding']:>6.3f} "
            f"{floor:>6} {r['bitrate_kbps']:>6.0f}  {r['verdict']['status']}"
        )
    json_out = getattr(args, 'json_out', None) or getattr(args, 'json', None)
    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('files', nargs='+')
    ap.add_argument('--json', dest='json_out')
    ap.add_argument('--face', default='')
    ap.add_argument('--hair', default='')
    ap.add_argument('--wall', default='')
    ap.add_argument('--reference-band')
    return run_cli(ap.parse_args(argv))


if __name__ == '__main__':
    raise SystemExit(main())
