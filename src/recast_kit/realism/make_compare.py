"""Build synced side-by-side (2-clip) or 2x2 (4-clip) comparison videos and 1:1 crops."""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .evaluate import probe_stream

FONT_PATHS = [
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',
]


def _font(size: int = 16):
    for p in FONT_PATHS:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _decode(path: str | Path, width: int, height: int) -> np.ndarray:
    proc = subprocess.run(
        ['ffmpeg', '-v', 'error', '-i', str(path),
         '-vf', f'scale={width}:{height}:flags=lanczos',
         '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f'Decode failed for {path}: {proc.stderr.decode("utf-8", "replace")[-240:]}')
    frame_bytes = width * height * 3
    usable = (len(proc.stdout) // frame_bytes) * frame_bytes
    return np.frombuffer(proc.stdout[:usable], np.uint8).reshape(-1, height, width, 3)


def _tag(img: Image.Image, text: str, size: int = 15) -> Image.Image:
    draw = ImageDraw.Draw(img, 'RGBA')
    f = _font(size)
    tw = draw.textlength(text, font=f)
    draw.rectangle([0, 0, tw + 14, size + 10], fill=(0, 0, 0, 175))
    draw.text((7, 3), text, font=f, fill=(255, 255, 255, 255))
    return img


def _crop_norm(img: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    arr = np.asarray(img)
    h, w = arr.shape[:2]
    y0, y1 = int(box[2] * h), int(box[3] * h)
    x0, x1 = int(box[0] * w), int(box[1] * w)
    # Ensure even output dimensions for libx264 yuv420p
    cw = max(16, ((x1 - x0) // 2) * 2)
    ch = max(16, ((y1 - y0) // 2) * 2)
    return Image.fromarray(arr[y0:y0 + ch, x0:x0 + cw])


def build_comparison(
    files: list[str | Path],
    labels: list[str],
    out: str | Path,
    *,
    layout: str = 'grid',
    audio_from: str | Path | None = None,
) -> Path:
    if len(files) not in (2, 3, 4) or len(files) != len(labels):
        raise ValueError('Provide 2, 3, or 4 clips with matching labels')
    info = probe_stream(files[0])
    width = max(32, (info['width'] // 2) * 2)
    height = max(32, (info['height'] // 2) * 2)
    fps = info['fps'] if info['fps'] > 0 else 16.0
    clips = [_decode(f, width, height) for f in files]
    n = min(len(c) for c in clips)
    if n == 0:
        raise RuntimeError('No frames available to build comparison')

    cols = 2 if len(files) >= 2 else 1
    rows = 1 if len(files) <= 2 else 2

    tile_w = max(32, ((width // (2 if rows == 2 else 1)) // 2) * 2)
    tile_h = max(32, ((height // (2 if rows == 2 else 1)) // 2) * 2)

    frames: list[Image.Image] = []
    for i in range(n):
        tiles = []
        for clip, lab in zip(clips, labels):
            im = Image.fromarray(clip[i])
            if layout == 'grid':
                tiles.append(_tag(im.resize((tile_w, tile_h), Image.LANCZOS), lab, 15))
            elif layout == 'face':
                tiles.append(_tag(_crop_norm(im, (0.22, 0.78, 0.06, 0.42)), lab, 13))
            else:
                tiles.append(_tag(_crop_norm(im, (0.14, 0.86, 0.02, 0.28)), lab, 13))
        tw, th = tiles[0].size
        canvas = Image.new('RGB', (tw * cols, th * rows), (0, 0, 0))
        for k, tile in enumerate(tiles):
            canvas.paste(tile, ((k % cols) * tw, (k // cols) * th))
        frames.append(canvas)

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audio_src = str(audio_from or files[0])
    cmd = [
        'ffmpeg', '-v', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{frames[0].width}x{frames[0].height}', '-r', f'{fps:.4f}', '-i', '-',
        '-i', audio_src, '-map', '0:v', '-map', '1:a?',
        '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p',
        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
        '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart',
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(np.asarray(frame, np.uint8).tobytes())
    proc.stdin.close()
    stderr = proc.stderr.read()
    if proc.wait() != 0:
        raise RuntimeError(f'Encode failed for {out_path}: {stderr.decode("utf-8", "replace")[-240:]}')
    print(f'wrote {out_path}')
    return out_path


def run_cli(args) -> int:
    build_comparison(args.files, args.labels, args.out, layout=args.layout, audio_from=args.audio)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--files', nargs='+', required=True)
    ap.add_argument('--labels', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--layout', default='grid', choices=['grid', 'face', 'hair'])
    ap.add_argument('--audio')
    return run_cli(ap.parse_args(argv))


if __name__ == '__main__':
    raise SystemExit(main())
