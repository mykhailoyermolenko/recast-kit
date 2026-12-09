"""Verify the Hugging Face Space analysis & charting functions locally on CPU."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SPACE_APP = ROOT / 'hf_space' / 'app.py'
SAMPLES = ROOT / 'hf_space' / 'samples'


def _load_space():
    spec = importlib.util.spec_from_file_location('recast_hf_space_app', SPACE_APP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hf_space_single_clip_and_ab_compare_on_bundled_samples():
    app = _load_space()
    clean = SAMPLES / 'sample_clean_phone.mp4'
    grainy = SAMPLES / 'sample_overgrained_ai.mp4'
    assert clean.is_file() and grainy.is_file()

    md_clean, chart_clean, data_clean = app.inspect_single_clip(str(clean))
    assert 'Verdict:' in md_clean
    assert isinstance(chart_clean, Image.Image)
    assert data_clean['fps'] == 30.0

    md_grain, chart_grain, data_grain = app.inspect_single_clip(str(grainy))
    assert 'OVER-NOISY (GRAIN TELL)' in md_grain
    assert isinstance(chart_grain, Image.Image)
    assert data_grain['noise_floor'] > data_clean['noise_floor']

    ab_md, ab_data = app.compare_two_clips(str(clean), str(grainy))
    assert 'A/B Filter Impact Report' in ab_md
    assert 'Grain overshoot' in ab_md
    assert ab_data['ssim_luma'] < 1.0


def test_deploy_script_rewrites_live_space_urls_cleanly(tmp_path):
    spec = importlib.util.spec_from_file_location('deploy_hf_space', ROOT / 'scripts' / 'deploy_hf_space.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    (tmp_path / 'docs' / 'walkthrough').mkdir(parents=True)
    (tmp_path / 'README.md').write_text('<a href="hf_space/">Demo</a> [Space](hf_space/)', encoding='utf-8')
    (tmp_path / 'docs' / 'walkthrough' / 'index.html').write_text(
        '<a href="https://github.com/mykhailoyermolenko/recast-kit/tree/main/hf_space">Demo</a>', encoding='utf-8')
    (tmp_path / 'docs' / 'LAUNCH_KIT.md').write_text('Live: <HF_SPACE_URL>', encoding='utf-8')

    url = 'https://huggingface.co/spaces/demo-user/recast-tells'
    changed = mod.update_live_space_links(tmp_path, url)
    assert len(changed) == 3
    assert url in (tmp_path / 'README.md').read_text(encoding='utf-8')
    assert url in (tmp_path / 'docs' / 'walkthrough' / 'index.html').read_text(encoding='utf-8')
    assert url in (tmp_path / 'docs' / 'LAUNCH_KIT.md').read_text(encoding='utf-8')
