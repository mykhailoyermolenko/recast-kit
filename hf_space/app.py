"""RecastKit — Free CPU Hugging Face Space ("AI Video Tells Checker").

Drop any AI video (Kling, Veo, Sora, Wan, Runway, SCAIL-2) to measure its AI tells
and see where it lands against genuine smartphone footage in ~5 seconds on CPU.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Allow running both directly from a repo checkout and inside a standalone HF Space
_REPO_SRC = Path(__file__).resolve().parents[1] / 'src'
if _REPO_SRC.is_dir() and str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from recast_kit.realism import analyse_tells, evaluate_pair

REPO_URL = 'https://github.com/mykhailoyermolenko/recast-kit'
COLAB_URL = 'https://colab.research.google.com/github/mykhailoyermolenko/recast-kit/blob/main/notebooks/RecastKit_Colab.ipynb'
WALKTHROUGH_URL = 'https://mykhailoyermolenko.github.io/recast-kit/'
SAMPLES_DIR = Path(__file__).resolve().parent / 'samples'

# Compact subset of verified 12-preset reference points for instant visual context
REFERENCE_POINTS = [
    ('pn-a-encode (Bare 4 Mbps · #1)', 0.653, '#4ade80'),
    ('AI Raw Baseline (16 fps)', 0.687, '#60a5fa'),
    ('CFR subtle (Natural 0.70)', 0.881, '#c084fc'),
    ('CamSim v2 subtle (0.45)', 1.081, '#fbbf24'),
    ('CamSim v2 primary (0.70)', 1.304, '#f87171'),
]


def _render_placement_chart(label: str, noise_floor: float | None, verdict_status: str) -> Image.Image:
    """Plot the uploaded clip's noise floor directly onto the Real-Phone Reference Band."""
    fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=140)
    bg, surf, border = '#0b0b10', '#13131c', '#272738'
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(surf)

    rows = list(REFERENCE_POINTS)
    if noise_floor is not None:
        clip_col = '#4ade80' if noise_floor <= 0.76 else '#f87171'
        rows.append((f'YOUR CLIP ({label[:22]})', float(noise_floor), clip_col))
    rows.sort(key=lambda item: item[1])

    ax.axvspan(0.0, 0.76, color='#4ade80', alpha=0.14, zorder=0)
    ax.axvline(0.76, color='#4ade80', linestyle='--', linewidth=1.5, zorder=1)

    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], height=0.58, color=[r[2] for r in rows], zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], color='#f4f4f6', fontsize=8.8, fontfamily='monospace')

    max_val = max([1.5] + [r[1] for r in rows])
    for idx, (name, val, col) in enumerate(rows):
        is_user = name.startswith('YOUR CLIP')
        ax.text(val + max_val * 0.015, idx, f'{val:.2f}' + ('  ◄ YOU' if is_user else ''),
                va='center', color=col, fontsize=8.8, fontweight='bold' if is_user else 'normal')

    ax.set_xlim(0, max_val * 1.24)
    ax.set_ylim(-0.7, len(rows) + 0.35)
    ax.text(0.02, len(rows) - 0.08, 'REAL-PHONE NOISE BAND (0.00 – 0.76)', color='#4ade80', fontsize=8.3, fontweight='bold')
    ax.set_xlabel('Native 8×8 Block Noise Floor (> 0.76 = artificial grain overshoot)', color='#a1a1aa', fontsize=9)
    ax.set_title(f'Where Your Clip Lands — {verdict_status}', color='#f4f4f6', fontsize=11, fontweight='bold', loc='left', pad=10)
    ax.grid(axis='x', color=border, linestyle=':', linewidth=0.8, zorder=0)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    for spine in ('left', 'bottom'):
        ax.spines[spine].set_color(border)
    ax.tick_params(colors='#a1a1aa', labelsize=8.5)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=140, facecolor=bg)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert('RGB')


def inspect_single_clip(video_path: str | None) -> tuple[str, Image.Image | None, dict]:
    """Analyze a single clip on CPU (capped to first 8s for fast Space response)."""
    if not video_path:
        return 'Upload an MP4/MOV/WebM clip (or click a sample below) to run the 5-second AI Tells check.', None, {}
    path = Path(video_path)
    result = analyse_tells(path, max_seconds=8.0)
    verdict = result['verdict']
    status = verdict['status']
    badge_icon = '✅' if status == 'IN REAL-PHONE BAND' else '⚠️'

    skin = f"`{result['skin_texture']:.4f}`" if result['skin_texture'] is not None else '*(no skin box pixels)*'
    floor = f"`{result['noise_floor']:.2f}`" if result['noise_floor'] is not None else '—'
    dead = f"`{result['dead_flat_pct']:.2f}%`" if result['dead_flat_pct'] is not None else '—'

    flags_md = '\n'.join(f'- {flag}' for flag in verdict['flags']) if verdict['flags'] else (
        '- No major noise-floor, cadence, or shimmer tells triggered against the reference phone band.'
    )

    report_md = f"""### {badge_icon} Verdict: `{status}`

{flags_md}

| Metric | Measured | What It Tells Your Eye |
| :--- | :---: | :--- |
| **Native 8×8 Noise Floor** | {floor} | Real smartphone band is `0.00–0.76`; higher usually means artificial grain |
| **Dead-Flat 8×8 Blocks** | {dead} | Share of encoder-flattened smooth blocks |
| **Frame Rate / Bitrate** | `{result['fps']:.1f} fps` · `{result['bitrate_kbps']:.0f} kbps` | Under `24 fps` is the loudest perceptual AI cadence tell |
| **Sharpness (`hf%`)** | `{result['hf_ratio'] * 100:.1f}%` | High-frequency edge share above half-Nyquist (low = upscaled softness) |
| **Skin Texture (Oklab)** | {skin} | Local high-pass energy inside skin band (very low = waxy/plastic skin) |
| **Hair Boil (Temporal)** | `{result['hair_boil']:.2f}` | Frame-to-frame shimmer in high-frequency strands (`> 1.15` = morphing) |
| **Gradient Banding** | `{result['banding']:.3f}` | Share of smooth background pixels stuck on quantized 8-bit steps |

---
**Run locally on your own batch (zero GPU):**
```bash
pip install "git+{REPO_URL}.git#egg=recast-kit[eval]"
recast tells {path.name}
```
"""
    chart = _render_placement_chart(path.name, result.get('noise_floor'), status)
    return report_md, chart, result


def compare_two_clips(raw_path: str | None, finished_path: str | None) -> tuple[str, dict]:
    """Compare a finished/upscaled/interpolated clip against its untouched raw source."""
    if not raw_path or not finished_path:
        return 'Upload both a **Before (Raw)** clip and an **After (Finished)** clip to measure detail loss vs realism.', {}
    m = evaluate_pair(raw_path, finished_path, max_samples=10)
    face_ratio = m.get('sharpness_face_ratio') or 1.0
    hair_ratio = m.get('sharpness_hair_ratio') or 1.0
    face_delta = (face_ratio - 1.0) * 100.0
    p_cand = m.get('probe') or {}
    p_src = m.get('probe_src') or {}

    warnings = []
    if face_ratio < 0.85:
        warnings.append(f'⚠️ **Detail loss alert:** Face high-frequency detail dropped by **{abs(face_delta):.0f}%** (`{face_ratio:.2f}×`).')
    if p_cand.get('noise_floor') is not None and p_cand['noise_floor'] > 0.76:
        warnings.append(f"⚠️ **Grain overshoot:** Noise floor rose to `{p_cand['noise_floor']:.2f}` (above `0.76` real-phone ceiling).")
    if not warnings:
        warnings.append('✅ **Clean pass:** Preserved facial structure without overshooting the real-phone noise ceiling.')

    md = f"""### A/B Filter Impact Report

{'  \n'.join(warnings)}

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Face Detail Retention** | `{face_ratio:.2f}×` (`{face_delta:+.0f}%`) | `< 0.85×` means the pass softened/melted facial edges |
| **Hair Detail Retention** | `{hair_ratio:.2f}×` | Ratio of hair-box Laplacian energy vs source |
| **Luma SSIM / PSNR** | `{m.get('ssim_luma')}` / `{m.get('psnr_luma')} dB` | Fidelity vs untouched source (ignore if camera-shaken) |
| **Oklab ΔE (Global / Skin)** | `{m.get('delta_e_oklab_mean')}` / `{m.get('delta_e_skin_mean')}` | Perceptual color shift |
| **Noise Floor (Before → After)** | `{p_src.get('noise_floor')}` → `{p_cand.get('noise_floor')}` | Real-phone band ceiling is `0.76` |
| **8×8 Blockiness (Before → After)** | `{m.get('blockiness_src')}` → `{m.get('blockiness_cand')}` | `1.00` = no grid boundaries |
"""
    return md, m


def build_demo():
    import gradio as gr

    samples = [
        [str(p)] for p in sorted(SAMPLES_DIR.glob('*.mp4'))
    ] if SAMPLES_DIR.is_dir() else []

    with gr.Blocks(title='RecastKit — AI Video Tells Checker', theme=gr.themes.Base(primary_hue='purple')) as demo:
        gr.Markdown(
            f"""# 🎬 RecastKit — AI Video Tells Checker (Zero GPU)
**We tested 12 "AI realism" presets. Every default grain filter overshot real smartphone noise.**
Drop any Kling, Veo, Sora, Wan, Runway, or SCAIL-2 clip below to see why it still reads as AI — in ~5 seconds on CPU.

[⭐ **Star RecastKit on GitHub**]({REPO_URL}) · [⚡ **Open Crash-Safe SCAIL-2 Colab**]({COLAB_URL}) · [🧭 **Interactive Architecture Walkthrough**]({WALKTHROUGH_URL})
"""
        )

        with gr.Tab('1. Single Clip — Does It Look Real?'):
            with gr.Row():
                with gr.Column(scale=1):
                    video_in = gr.Video(label='Drop any AI video (first 8s analyzed on CPU)')
                    run_btn = gr.Button('Analyze AI Tells', variant='primary')
                    if samples:
                        gr.Examples(examples=samples, inputs=[video_in], label='1-Click Sample Clips')
                with gr.Column(scale=2):
                    verdict_md = gr.Markdown('Upload a video or click a sample clip to start.')
                    chart_out = gr.Image(label='Real-Phone Band Placement', type='pil')
                    raw_json = gr.JSON(label='Raw Measured JSON', visible=True)
            run_btn.click(inspect_single_clip, inputs=[video_in], outputs=[verdict_md, chart_out, raw_json])

        with gr.Tab('2. A/B Compare — Did My Filter Help or Hurt?'):
            with gr.Row():
                raw_in = gr.Video(label='Before (Untouched Raw Clip)')
                fin_in = gr.Video(label='After (Finished / Upscaled / Interpolated)')
            ab_btn = gr.Button('Compare Before vs After', variant='primary')
            ab_md = gr.Markdown()
            ab_json = gr.JSON(label='Full Pairwise Metrics JSON')
            ab_btn.click(compare_two_clips, inputs=[raw_in, fin_in], outputs=[ab_md, ab_json])

    return demo


if __name__ == '__main__':
    build_demo().launch()
