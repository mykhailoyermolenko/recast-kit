"""End-to-end CPU unit tests for RecastKit's CPU-only realism checker."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from recast_kit.cli import main as cli_main
from recast_kit.realism import analyse_tells, classify_verdict, evaluate_pair, measure_texture_band
from recast_kit.realism.compare import build_scorecard
from recast_kit.realism.make_compare import build_comparison
from recast_kit.realism.probe import block_stats


def _make_synthetic_clip(path: Path, *, fps: int = 30, frames: int = 16, width: int = 160, height: int = 240,
                         noise_sd: float = 0.0, blur: bool = False, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base = np.zeros((height, width, 3), dtype=np.float32)
    # Smooth left wall + warm skin-hue oval in face box + high-freq hair texture at top
    base[..., 0] = 90.0 + 40.0 * (xx / width)
    base[..., 1] = 85.0 + 35.0 * (yy / height)
    base[..., 2] = 95.0 + 30.0 * (xx / width)

    cx, cy = width * 0.5, height * 0.25
    face_mask = ((xx - cx) / (width * 0.22)) ** 2 + ((yy - cy) / (height * 0.14)) ** 2 <= 1.0
    base[face_mask] = np.array([210.0, 168.0, 142.0], dtype=np.float32)
    # Subtle natural skin texture + hair strands
    hair_band = (yy >= height * 0.04) & (yy <= height * 0.20) & (xx >= width * 0.20) & (xx <= width * 0.80)
    stripes = (np.sin(xx * 0.7) * 28.0 + np.cos(yy * 0.5) * 16.0)[..., None]
    base[hair_band] = np.clip(np.array([75.0, 58.0, 48.0]) + stripes[hair_band], 0, 255)
    base[face_mask] = np.clip(base[face_mask] + np.sin(xx[face_mask] * 1.1)[:, None] * 6.0, 0, 255)

    cmd = [
        'ffmpeg', '-y', '-v', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(fps), '-i', '-',
        '-f', 'lavfi', '-i', f'anullsrc=r=44100:cl=stereo:d={frames / fps:.4f}',
    ]
    if blur:
        cmd += ['-vf', 'gblur=sigma=2.0']
    cmd += [
        '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-shortest', '-movflags', '+faststart', str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for idx in range(frames):
        frame = base.copy()
        frame = np.roll(frame, idx % 3, axis=1)
        if noise_sd > 0:
            frame += rng.normal(0.0, noise_sd, frame.shape).astype(np.float32)
        arr = np.clip(np.rint(frame), 0, 255).astype(np.uint8)
        proc.stdin.write(arr.tobytes())
    proc.stdin.close()
    err = proc.stderr.read()
    assert proc.wait() == 0, err.decode('utf-8', 'replace')
    return path


def test_texture_probe_reads_flat_and_noisy_monotonically():
    rng = np.random.default_rng(11)
    flat = np.full((256, 256), 128.0, dtype=np.float32)
    dead, floor, med = block_stats(flat)
    assert dead == 100.0
    assert floor == 0.0
    assert med == 0.0

    floors = []
    for sd in (1.0, 2.5, 5.0):
        noisy = np.clip(np.rint(flat + rng.normal(0, sd, flat.shape)), 0, 255).astype(np.uint8).astype(np.float32)
        d, fl, md = block_stats(noisy)
        assert d == 0.0
        assert md > 0.0
        floors.append(fl)
    assert floors[0] < floors[1] < floors[2]


def test_tells_detects_over_noisy_and_low_fps_clips(tmp_path):
    clean = _make_synthetic_clip(tmp_path / 'clean30.mp4', fps=30, noise_sd=0.0)
    grainy = _make_synthetic_clip(tmp_path / 'grainy30.mp4', fps=30, noise_sd=14.0)
    slow = _make_synthetic_clip(tmp_path / 'slow16.mp4', fps=16, noise_sd=0.0)

    r_clean = analyse_tells(clean)
    r_grainy = analyse_tells(grainy)
    r_slow = analyse_tells(slow)

    assert r_clean['fps'] == 30.0
    assert r_grainy['noise_floor'] > r_clean['noise_floor']
    assert r_grainy['verdict']['status'] == 'OVER-NOISY (GRAIN TELL)'
    assert r_slow['verdict']['status'] == 'LOW-FPS CADENCE TELL'
    assert r_clean['skin_texture'] is not None


def test_evaluate_pair_measures_blur_detail_loss_and_scorecard(tmp_path):
    src = _make_synthetic_clip(tmp_path / 'src.mp4', fps=30, noise_sd=0.0)
    blurred = _make_synthetic_clip(tmp_path / 'blurred.mp4', fps=30, blur=True)

    m = evaluate_pair(src, blurred, max_samples=6)
    assert 0.0 < m['ssim_luma'] < 1.0
    assert m['sharpness_face_ratio'] < 0.75
    assert m['probe']['noise_floor'] is not None

    m_path = tmp_path / 'metrics.json'
    m['label'] = 'blurred-test'
    m['cand_file'] = 'blurred.mp4'
    m_path.write_text(json.dumps(m), encoding='utf-8')

    card = build_scorecard([m_path], tmp_path / 'report')
    assert len(card['rows']) == 1
    assert (tmp_path / 'report' / 'scorecard.md').is_file()


def test_cli_tells_eval_and_compare_end_to_end(tmp_path):
    src = _make_synthetic_clip(tmp_path / 'a.mp4', fps=30)
    cand = _make_synthetic_clip(tmp_path / 'b.mp4', fps=30, noise_sd=8.0)

    tells_json = tmp_path / 'tells.json'
    assert cli_main(['tells', str(src), str(cand), '--json', str(tells_json)]) == 0
    rows = json.loads(tells_json.read_text(encoding='utf-8'))
    assert len(rows) == 2

    eval_json = tmp_path / 'eval.json'
    assert cli_main(['eval', '--src', str(src), '--cand', str(cand), '--label', 'grainy', '--json', str(eval_json)]) == 0
    assert json.loads(eval_json.read_text(encoding='utf-8'))['label'] == 'grainy'

    grid = tmp_path / 'compare.mp4'
    assert cli_main(['compare', '--files', str(src), str(cand), '--labels', 'raw', 'grainy', '--out', str(grid)]) == 0
    assert grid.is_file() and grid.stat().st_size > 1000

    face_crop = build_comparison([src, cand], ['raw', 'grainy'], tmp_path / 'face.mp4', layout='face')
    assert face_crop.is_file()
    assert measure_texture_band(src) is not None
    assert classify_verdict({'fps': 30, 'noise_floor': 0.5, 'hf_ratio': 0.12, 'hair_boil': 0.5})['status'] == 'IN REAL-PHONE BAND'


def test_reference_band_accepts_shipped_phone_measurements(tmp_path):
    from recast_kit.realism.tells import load_reference_band

    shipped = Path(__file__).resolve().parents[1] / 'benchmarks' / 'realism' / 'real-phone-band.json'
    band = load_reference_band(shipped)
    # The AI baseline record (role "ai") must not widen the phone band.
    assert band['noise_floor_min'] == 0.0
    assert band['noise_floor_max'] == 0.755
    assert band['median_block_sd_low'] == 0.716 and band['median_block_sd_high'] == 4.325

    custom = tmp_path / 'band.json'
    custom.write_text(json.dumps({'noise_floor_max': 0.5}), encoding='utf-8')
    assert load_reference_band(custom) == {'noise_floor_max': 0.5}
    assert classify_verdict({'fps': 30, 'noise_floor': 0.6, 'hf_ratio': 0.12, 'hair_boil': 0.5},
                            band=load_reference_band(custom))['status'] == 'OVER-NOISY (GRAIN TELL)'

    clip = _make_synthetic_clip(tmp_path / 'a.mp4', fps=30)
    assert cli_main(['tells', str(clip), '--reference-band', str(shipped)]) == 0


def test_tells_rejects_still_images_with_a_clean_error(tmp_path, capsys):
    still = tmp_path / 'frame.png'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=size=160x240',
                    '-frames:v', '1', str(still)], check=True)
    assert cli_main(['tells', str(still)]) == 1
    assert 'still image' in capsys.readouterr().err


def test_checker_reports_missing_ffmpeg_without_traceback(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('PATH', str(tmp_path))
    assert cli_main(['tells', str(tmp_path / 'clip.mp4')]) == 2
    err = capsys.readouterr().err
    assert 'ffmpeg and ffprobe not found' in err and 'Install FFmpeg' in err
