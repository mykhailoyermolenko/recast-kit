"""End-to-end CLI smoke tests for inventory, v2 manifest upgrade, probe, and benchmark assets."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from recast_kit.cli import main as cli_main

ROOT = Path(__file__).resolve().parents[1]


def _make_clip(path: Path, seconds: float = 1.0) -> Path:
    subprocess.run([
        'ffmpeg', '-y', '-v', 'error',
        '-f', 'lavfi', '-i', f'testsrc2=size=160x240:rate=30:duration={seconds}',
        '-f', 'lavfi', '-i', f'anullsrc=r=44100:cl=stereo:d={seconds}',
        '-c:v', 'libx264', '-crf', '22', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-shortest', str(path),
    ], check=True)
    return path


def test_cli_inventory_and_modernize_manifest_with_demo_character(tmp_path):
    clips = tmp_path / 'clips'
    clips.mkdir()
    _make_clip(clips / 'clip_01_closeup.mp4', 1.0)
    _make_clip(clips / 'clip_02_stairs.mp4', 1.2)

    v1 = tmp_path / 'manifest.json'
    v2 = tmp_path / 'run-v2.json'
    assert cli_main([
        'inventory', '--source', str(clips),
        '--character', str(ROOT / 'examples' / 'demo-character.json'),
        '--manifest', str(v1),
    ]) == 0
    m1 = json.loads(v1.read_text(encoding='utf-8'))
    assert m1['unique_videos'] == 2
    by_src = {j['source']: j for j in m1['jobs']}
    assert by_src['clip_01_closeup.mp4']['reference'] == 'nova-closeup-pose-matched.png'
    assert by_src['clip_02_stairs.mp4']['reference'] == 'nova-full-body.png'

    assert cli_main([
        'modernize', 'manifest', '--from', str(v1),
        '--pilot', '--profile', 'fast-relight', '--adaptive-windows',
        '--cache-conditioning', '--output', str(v2),
    ]) == 0
    m2 = json.loads(v2.read_text(encoding='utf-8'))
    assert m2['schema_version'] == 2
    assert len(m2['jobs']) == 2
    assert m2['profiles']['fast-relight']['adaptive_windows'] is True
    assert m2['profiles']['fast-relight']['cache_conditioning'] is True


def test_cli_probe_runs_cleanly_without_gpu():
    assert cli_main(['probe']) == 0


def test_cli_score_pilot_passes_and_fails_cleanly(tmp_path):
    good = tmp_path / 'good.json'
    good.write_text(json.dumps({
        'clip-a': {'playback': 'win', 'new_severe_defect': False},
        'clip-b': {'playback': 'win', 'new_severe_defect': False},
        'clip-c': {'playback': 'win', 'new_severe_defect': False},
        'clip-d': {'playback': 'tie', 'new_severe_defect': False},
    }), encoding='utf-8')
    assert cli_main(['modernize', 'score-pilot', '--scorecard', str(good)]) == 0

    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps({
        'clip-a': {'playback': 'win', 'new_severe_defect': True},
        'clip-b': {'playback': 'win', 'new_severe_defect': False},
    }), encoding='utf-8')
    assert cli_main(['modernize', 'score-pilot', '--scorecard', str(bad)]) == 2


def test_published_benchmark_jsons_and_assets_are_present():
    for rel in (
        'benchmarks/realism/presets-scorecard.json',
        'benchmarks/realism/full-scorecard.json',
        'benchmarks/realism/real-phone-band.json',
    ):
        data = json.loads((ROOT / rel).read_text(encoding='utf-8'))
        assert data
    for figure in ('noise-floor', 'checks', 'resume'):
        for theme in ('light', 'dark'):
            p = ROOT / 'assets' / 'readme' / f'{figure}-{theme}.svg'
            assert p.is_file() and p.read_text(encoding='utf-8').lstrip().startswith('<svg')
