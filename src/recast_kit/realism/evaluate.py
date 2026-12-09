"""Streaming pairwise video realism evaluator (CPU, zero scikit-image dependency).

Compares a candidate clip against an untouched source and reports:
  - texture: dead-flat %, noise floor, median 8x8 block sd (native crop)
  - fidelity: PSNR, Gaussian-windowed luma SSIM, Oklab delta-E (global and skin)
  - detail: Laplacian variance ratio (whole frame, face box, hair box)
  - temporal: static-region shimmer ratio, exposure flicker, noise-vs-luma correlation
  - encode: bitrate, 8x8 boundary blockiness, pixel format, audio/duration contract
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .probe import measure as measure_texture_band

FACE = (0.22, 0.78, 0.06, 0.42)
HAIR = (0.14, 0.86, 0.02, 0.26)


def _sh(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True)


def ssim_luma(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    """Pure-SciPy Gaussian-windowed SSIM matching Wang et al. (2004)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    sigma = 1.5
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_a = gaussian_filter(a, sigma=sigma)
    mu_b = gaussian_filter(b, sigma=sigma)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = gaussian_filter(a * a, sigma=sigma) - mu_a2
    sig_b2 = gaussian_filter(b * b, sigma=sigma) - mu_b2
    sig_ab = gaussian_filter(a * b, sigma=sigma) - mu_ab
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    pad = min(5, a.shape[0] // 4, a.shape[1] // 4)
    if pad > 0:
        ssim_map = ssim_map[pad:-pad, pad:-pad]
    return float(np.mean(ssim_map))


def probe_stream(path: str | Path) -> dict:
    p = _sh([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,r_frame_rate,pix_fmt,nb_frames,bit_rate,color_space:format=duration,bit_rate,size',
        '-of', 'json', str(path),
    ])
    js = json.loads(p.stdout or '{}')
    st = (js.get('streams') or [{}])[0]
    fmt = js.get('format') or {}
    num, den = (st.get('r_frame_rate') or '0/1').split('/')
    fps = float(num) / float(den or 1)
    audio = json.loads(_sh([
        'ffprobe', '-v', 'error', '-select_streams', 'a',
        '-show_entries', 'stream=codec_name', '-of', 'json', str(path),
    ]).stdout or '{}').get('streams')
    return {
        'width': int(st.get('width') or 0),
        'height': int(st.get('height') or 0),
        'fps': round(fps, 3),
        'pix_fmt': st.get('pix_fmt'),
        'nb_frames': int(st.get('nb_frames') or 0),
        'duration_s': round(float(fmt.get('duration') or 0), 4),
        'size_bytes': int(fmt.get('size') or 0),
        'bitrate_kbps': round(float(fmt.get('bit_rate') or 0) / 1000.0, 1),
        'color_space': st.get('color_space'),
        'has_audio': bool(audio),
    }


def stream_frames(path: str | Path, width: int, height: int):
    """Yield (H, W, 3) uint8 frames without holding the entire clip in RAM."""
    proc = subprocess.Popen(
        ['ffmpeg', '-v', 'error', '-i', str(path),
         '-vf', f'scale={width}:{height}:flags=bicubic',
         '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
        stdout=subprocess.PIPE,
        bufsize=width * height * 3 * 2,
    )
    size = width * height * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def luma(frame: np.ndarray) -> np.ndarray:
    f = frame.astype(np.float32) / 255.0
    return 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_oklab(rgb: np.ndarray) -> np.ndarray:
    lin = srgb_to_linear(np.clip(rgb, 0.0, 1.0))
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
    return lms @ m2.T


def _crop(arr: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    h, w = arr.shape[:2]
    y0, y1 = max(0, int(box[2] * h)), min(h, max(int(box[2] * h) + 4, int(box[3] * h)))
    x0, x1 = max(0, int(box[0] * w)), min(w, max(int(box[0] * w) + 4, int(box[1] * w)))
    return arr[y0:y1, x0:x1]


def laplacian_var(gray: np.ndarray) -> float:
    lap = (-4.0 * gray + np.roll(gray, 1, 0) + np.roll(gray, -1, 0)
           + np.roll(gray, 1, 1) + np.roll(gray, -1, 1))
    return float(lap[1:-1, 1:-1].var())


def blocks(lum: np.ndarray, bs: int = 8) -> tuple[np.ndarray, np.ndarray]:
    h, w = lum.shape
    h8, w8 = (h // bs) * bs, (w // bs) * bs
    b = lum[:h8, :w8].reshape(h8 // bs, bs, w8 // bs, bs).transpose(0, 2, 1, 3).reshape(-1, bs * bs)
    return b.mean(1), b.std(1)


def blockiness(lum: np.ndarray) -> float:
    g = np.abs(np.diff(lum, axis=1)).mean(axis=0)
    idx = np.arange(len(g))
    on = g[(idx % 8) == 7].mean() if (idx % 8 == 7).any() else 0.0
    off = g[(idx % 8) != 7].mean() if (idx % 8 != 7).any() else 1e-9
    return float(on / max(off, 1e-9))


def probe_clip(path: str | Path) -> dict:
    r = measure_texture_band(path)
    if r is None:
        return {'error': 'could not sample native crops'}
    return {k: r.get(k) for k in ('dead_flat_pct', 'noise_floor', 'median_block_sd')}


def metrics(
    src: str | Path,
    cand: str | Path,
    max_samples: int = 12,
    face: tuple[float, float, float, float] = FACE,
    hair: tuple[float, float, float, float] = HAIR,
) -> dict:
    sa, ca = probe_stream(src), probe_stream(cand)
    width, height = sa['width'], sa['height']
    n = sa['nb_frames'] or max(1, int(round(sa['duration_s'] * max(sa['fps'], 1.0))))
    sample = set(np.linspace(0, max(n - 1, 1), min(max_samples, max(n, 2))).astype(int).tolist())

    mse_sum, seen = 0.0, 0
    ssim_vals: list[float] = []
    de_vals: list[float] = []
    skin_de: list[float] = []
    lap: dict[str, list[float]] = {k: [] for k in ('full_c', 'face_c', 'hair_c', 'full_s', 'face_s', 'hair_s')}
    block_means_c: list[np.ndarray] = []
    block_means_s: list[np.ndarray] = []
    frame_means_c: list[float] = []
    frame_means_s: list[float] = []
    nl_corr: list[float] = []
    blocky_s = blocky_c = None
    skin_mask = None

    for i, (a, b) in enumerate(zip(stream_frames(src, width, height), stream_frames(cand, width, height))):
        la, lb = luma(a), luma(b)
        mse_sum += float(np.mean((la - lb) ** 2)) * la.size
        seen += la.size
        if i in sample:
            ssim_vals.append(ssim_luma(la, lb, data_range=1.0))
            oa = linear_to_oklab(a.astype(np.float32) / 255.0)
            ob = linear_to_oklab(b.astype(np.float32) / 255.0)
            de = np.sqrt(
                (oa[..., 0] - ob[..., 0]) ** 2
                + (oa[..., 1] - ob[..., 1]) ** 2
                + (oa[..., 2] - ob[..., 2]) ** 2
            ) * 100.0
            de_vals.append(float(de.mean()))
            if skin_mask is None:
                hue = np.degrees(np.arctan2(oa[..., 2], oa[..., 1])) % 360.0
                m = (
                    (hue > 30.0) & (hue < 80.0)
                    & ((oa[..., 1] ** 2 + oa[..., 2] ** 2) > 0.0004)
                    & (oa[..., 0] > 0.45) & (oa[..., 0] < 0.9)
                )
                fm = np.zeros((height, width), bool)
                fm[int(face[2] * height):int(face[3] * height), int(face[0] * width):int(face[1] * width)] = True
                skin_mask = m & fm
            if skin_mask is not None and skin_mask.sum() > 200:
                skin_de.append(float(de[skin_mask].mean()))
            lap['full_c'].append(laplacian_var(lb))
            lap['full_s'].append(laplacian_var(la))
            lap['face_c'].append(laplacian_var(_crop(lb, face)))
            lap['face_s'].append(laplacian_var(_crop(la, face)))
            lap['hair_c'].append(laplacian_var(_crop(lb, hair)))
            lap['hair_s'].append(laplacian_var(_crop(la, hair)))
            hp = lb - (np.roll(lb, 1, 0) + np.roll(lb, -1, 0) + np.roll(lb, 1, 1) + np.roll(lb, -1, 1)) / 4.0
            _, sb = blocks(np.abs(hp))
            bl, _ = blocks(lb)
            if sb.std() > 1e-9 and bl.std() > 1e-9:
                nl_corr.append(float(np.corrcoef(bl, sb)[0, 1]))
            if blocky_s is None:
                blocky_s, blocky_c = blockiness(la), blockiness(lb)
        block_means_c.append(blocks(lb)[0].astype(np.float32))
        block_means_s.append(blocks(la)[0].astype(np.float32))
        frame_means_c.append(float(lb.mean()))
        frame_means_s.append(float(la.mean()))

    if seen == 0:
        raise RuntimeError(f'No frames decoded from {src} / {cand}')

    res: dict = {'frames': seen // (width * height), 'width': width, 'height': height}
    res['psnr_luma'] = round(10.0 * np.log10(1.0 / max(mse_sum / seen, 1e-12)), 3)
    res['ssim_luma'] = round(float(np.mean(ssim_vals)), 5) if ssim_vals else None
    res['delta_e_oklab_mean'] = round(float(np.mean(de_vals)), 3) if de_vals else None
    res['delta_e_skin_mean'] = round(float(np.mean(skin_de)), 3) if skin_de else None
    res['skin_px_share'] = round(float(skin_mask.mean()) * 100.0, 2) if skin_mask is not None else None

    for k in ('full', 'face', 'hair'):
        res[f'sharpness_{k}'] = round(float(np.mean(lap[f'{k}_c'])), 5) if lap[f'{k}_c'] else None
        res[f'sharpness_{k}_src'] = round(float(np.mean(lap[f'{k}_s'])), 5) if lap[f'{k}_s'] else None
    res['sharpness_face_ratio'] = (
        round(float(res['sharpness_face'] / max(res['sharpness_face_src'] or 1e-9, 1e-9)), 4)
        if lap['face_c'] else None
    )
    res['sharpness_hair_ratio'] = (
        round(float(res['sharpness_hair'] / max(res['sharpness_hair_src'] or 1e-9, 1e-9)), 4)
        if lap['hair_c'] else None
    )

    if len(block_means_c) > 1:
        bm_c = np.stack(block_means_c)
        bm_s = np.stack(block_means_s)
        tstd_c = np.std(np.diff(bm_c, axis=0), axis=0)
        tstd_s = np.std(np.diff(bm_s, axis=0), axis=0)
        static = tstd_s <= np.percentile(tstd_s, 25)
        mid = (bm_s.mean(0) > 0.25) & (bm_s.mean(0) < 0.85)
        sel = static & mid
        if sel.sum() > 20:
            res['static_shimmer_src'] = round(float(tstd_s[sel].mean()), 5)
            res['static_shimmer_cand'] = round(float(tstd_c[sel].mean()), 5)
            res['static_shimmer_ratio'] = round(float(tstd_c[sel].mean() / max(tstd_s[sel].mean(), 1e-9)), 3)
        res['flicker_src'] = round(float(np.std(np.diff(frame_means_s)) * 1000.0), 4)
        res['flicker_index'] = round(float(np.std(np.diff(frame_means_c)) * 1000.0), 4)
    res['noise_luma_corr'] = round(float(np.mean(nl_corr)), 4) if nl_corr else None
    res['blockiness_src'] = round(blocky_s, 4) if blocky_s is not None else None
    res['blockiness_cand'] = round(blocky_c, 4) if blocky_c is not None else None
    res['probe'] = probe_clip(cand)
    res['probe_src'] = probe_clip(src)
    res['src'] = sa
    res['cand'] = ca
    return res


def run_cli(args) -> int:
    face = tuple(float(v) for v in args.face.split(',')) if args.face else FACE
    hair = tuple(float(v) for v in args.hair.split(',')) if args.hair else HAIR
    m = metrics(args.src, args.cand, face=face, hair=hair)
    m['label'] = args.label
    m['cand_file'] = Path(args.cand).name
    json_out = getattr(args, 'json_out', None) or getattr(args, 'json', None)
    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(m, indent=2) + '\n', encoding='utf-8')
    p, q = m['probe'], m['probe_src']
    print(
        f"{args.label}: psnr {m['psnr_luma']} ssim {m['ssim_luma']} dE {m['delta_e_oklab_mean']} "
        f"| texture dead {p.get('dead_flat_pct')}% floor {p.get('noise_floor')} sd {p.get('median_block_sd')} "
        f"(src {q.get('dead_flat_pct')}% / {q.get('noise_floor')} / {q.get('median_block_sd')}) "
        f"| shimmer x{m.get('static_shimmer_ratio')} blocky {m.get('blockiness_cand')} "
        f"| face sharp x{m.get('sharpness_face_ratio')}"
    )
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--src', required=True)
    ap.add_argument('--cand', required=True)
    ap.add_argument('--label', default='candidate')
    ap.add_argument('--json', dest='json_out', required=True)
    ap.add_argument('--face', default='')
    ap.add_argument('--hair', default='')
    return run_cli(ap.parse_args(argv))


if __name__ == '__main__':
    raise SystemExit(main())
