# Contributing to RecastKit

Thanks for wanting to make open-weight video character replacement and realism evaluation more honest and reliable!

## Local Setup (CPU Only)

All 150+ unit and integration tests run locally on CPU using real `ffmpeg` streams in ~30 seconds.

```bash
git clone https://github.com/mykhailoyermolenko/recast-kit.git
cd recast-kit
python3 -m pip install -e ".[eval,dev]"
ruff check src scripts tests hf_space
pytest -q
```

Prerequisites: Python `>= 3.12`, `ffmpeg`, and `ffprobe`.

## High-Impact Areas for Contributions

1. **New Character-Replacement Backbones**: The `Wan2.2-Animate-14B` challenger is scaffolded in `scripts/studio_models.py` and evaluated on the same reproducible window/timeline contract. Adapters for `MoCha-14B` and `SteadyDancer` are welcome.
2. **Realism Ruler & Benchmarks**:
   - Real smartphone reference clips (CC0 / owned footage) to broaden `benchmarks/realism/real-phone-band.json` across iPhone, Pixel, and Android cameras.
   - Additional CPU-only metrics (e.g., 2D FFT radial spectrum slope, codec macroblock stats, auto-face ROI detection).
3. **Inference Optimization**: SageAttention2, `torch.compile`, FP8 quantization quality ablations, or split-sigma seam blending.
4. **Still-Photo Realism Polishing**: Open-weight post-generation skin/eye/ISP refinement tracks outlined in [docs/ROADMAP.md](docs/ROADMAP.md).

## Pull Request Guidelines

- Keep GPU-only libraries (`torch`, `cv2`, `diffusers`, `huggingface_hub`) **lazily imported** so CPU tests and `recast tells` / `recast eval` never require CUDA.
- Never commit copyrighted footage, personal likenesses, or model weights.
- Include unit tests using synthetic FFmpeg clips in `tmp_path` for any media, queue, or realism-ruler change.
- Run `ruff check src scripts tests hf_space` and `pytest -q` before opening a PR.
