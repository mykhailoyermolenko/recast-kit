# AGENTS.md — Guide for AI Coding Agents

This file gives coding agents (Claude Code, Cursor, Codex, Antigravity, OpenCode) an instant map of **RecastKit**.

## What This Repo Does

1. **CPU-only AI Video Realism Ruler (`src/recast_kit/realism/`)**:
   - `recast tells <clip...>` (`tells.py`): Scores `hf_ratio`, Oklab `skin_texture`, `hair_boil`, `banding`, native 8×8 `noise_floor` (`probe.py`), and verdict against the real-phone capture band.
   - `recast eval --src <raw> --cand <out> --json <metrics.json>` (`evaluate.py`): Streaming pairwise PSNR, Gaussian-windowed SSIM (pure SciPy), Oklab ΔE, Laplacian face/hair detail retention, static shimmer, and 8×8 blockiness.
   - `recast compare --files ... --labels ... --out <grid.mp4>` (`make_compare.py`): Synced 1×2 / 2×2 and 1:1 face/hair crop videos with audio.
2. **Resumable Video Character-Replacement Engine (`src/recast_kit/`)**:
   - `jobs.py`: Character profile loader (`examples/demo-character.json`) + deterministic job fingerprinting.
   - `media.py`: Bounded FFmpeg probing, aspect-preserving normalization, padding (`81 + 76k`), inverse-crop muxing, and exact AAC audio restoration.
   - `runtime.py`: Pinned `SCAIL-2` / `SCAIL-Pose` setup, FSDP2→BF16 safetensors conversion (`987 → 1,307` tensors), zero-copy `meta`-device BF16 loader with RoPE rebuild.
   - `pipeline_v2.py`, `engine_v2.py`, `queue_v2.py`: Seekable sliding-window journaling (lossless RGB + exact decoded tails + chained SHA-256), adaptive window selection (`{81, 85, 89}`), resident VAE/CLIP/T5 `ConditioningCache`, complete adapter delta fusion (`488` LoRA pairs + `285` direct `.diff`), `flock` worker locking, and GPU compute-unit budget guards.
   - `finish_v2.py`, `qa_v2.py`, `track_v2.py`, `studio.py`: Linear-light compositing with exposed-actor guard, modular finishing adapters (`GIMM-VFI`, `MatAnyone 2`, `RelayVSR X2`), and SHA-256-bound human review & release gates.
3. **CPU web demo for a Hugging Face Space (`hf_space/`)**:
   - Gradio app exposing `tells` (Single Clip) and `eval` (A/B Compare) on CPU.

## Exact Verification Commands

```bash
python3 -m pip install -e ".[eval,dev]"
ruff check src scripts tests hf_space
pytest -q
```

## Architecture Invariants (Do Not Break)

- **Lazy GPU imports**: Never import `torch`, `cv2`, `diffusers`, or `huggingface_hub` at module top level in `src/recast_kit/` so CPU tests and `recast tells` / `recast eval` work without CUDA.
- **No shell=True**: External adapters in `finish_v2.py` must execute explicit argv lists only.
- **Atomic writes**: State JSONs and checkpoint manifests must use `atomic_json()` (`tempfile` + `fsync` + `os.replace`).
- **No secret leakage**: Never persist `HF_TOKEN` or credentials in manifests, reports, or `model-paths.json`.
- **Technical completion ≠ visual approval**: `publish_candidate()` must require a SHA-256-matched human acceptance review record.
