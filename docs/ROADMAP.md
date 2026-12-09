# Open R&D Roadmap

RecastKit is a beta toolkit built around the core *engineering* problems of open-weight video character replacement (resumable window journals, zero-copy BF16 loading, complete adapter delta fusion, exact audio/timeline contracts, and CPU-only realism evaluation). The engine's recovery and release logic is tested on CPU without the real models.

What remains unsolved across the open-source ecosystem are **model-level generative bottlenecks** and **self-hosted still-photo photorealism**. Contributions and controlled ablations are welcome across all five tracks below:

---

## Track 1 — Next-Gen Character-Replacement Backbones (Solving Driving-Signal Coupling)

SCAIL-2 drives motion using 0.5× downsampled source RGB (`H//2, W//2`), which simultaneously compresses fine finger/hair cues 4× in area and leaks source-actor hairstyle/geometry.

- **`Wan2.2-Animate-14B`** *(challenger scaffolding already in `scripts/studio_models.py`)*: Disentangled skeletal pose + implicit facial feature encoder + auxiliary relighting LoRA.
- **`MoCha-14B`**: Single-frame designation mask + Condition-Aware RoPE + RL post-training (eliminating brittle per-frame SAM masks).
- **`SteadyDancer` & `Phantom-Wan`**: Strict first-frame locking and multi-reference subject alignment.
- **Controlled Bake-Off Protocol**: Evaluate every candidate on identical 49-frame excerpts + full multi-window sequences using `recast eval` and `recast modernize studio-score`.

## Track 2 — Native Single-Character Identity LoRA Training

Zero-shot single-frame reference cutouts force a 14B model to guess 3D head/hair physics from one static pose.

- Benchmark Rank 32–64 character LoRAs (via `musubi-tuner` / `ai-toolkit`) targeting cross-attention/projection layers (`add_k_proj`, `add_v_proj`) while freezing temporal motion layers.
- Measure weight-space interference when composing Identity LoRA + Speed Distill (`i2v`/`t2v`) + Relighting LoRAs.
- Automate pose-matched anchor generation via open-weight `Qwen-Image-Edit-2511` (scaffolded in `scripts/studio_models.py anchor`).

## Track 3 — Breaking the 10× Inference Cost Wall

- Benchmark **SageAttention2**, **FP8 (`e4m3fn`)**, **`torch.compile`**, and **TeaCache / First-Block-Cache** on 80 GB A100 and 24–48 GB RTX 4090 / L40S cards.
- Evaluate **Split-Sigma / Hybrid Schedules** (undistilled early steps for global anatomy → distilled late steps for speed) to close the gap between the 8-step and 40-step profiles. Per-window time is not benchmarked yet.

## Track 4 — Expanding the CPU-Only Realism Ruler

- Community-contributed CC0 genuine smartphone corpus (iPhone 15/16/17, Pixel, Samsung — indoor, dim, outdoor daylight) to build scene-stratified real-phone bands.
- Optional automatic face/hair/wall ROI detection (removing manual box tuning on arbitrary aspect ratios).
- 2D FFT radial spectral slope and DCT quantization metrics for detecting diffusion high-frequency rolloff.

## Track 5 — Self-Hosted Still-Photo Photorealism Polishing

Classical filters cannot fix synthetic skin pores, dead eye catchlights, or melted micro-details on AI-generated stills. Planned open-weight hybrid track:

1. **Semantic Region-Routed Refinement + Frequency Separation**: Lock low-frequency bone structure/geometry while synthesizing biologically plausible skin micro-texture, coherent eye catchlights, and natural hair strands (`FLUX.1-Krea-dev` / `Qwen-Image` / `SUPIR` / `FaithDiff` shootout with hard `ArcFace ≥ 0.92` identity lock).
2. **Ambient Lighting Grounding & Linear-Light Smartphone ISP**: Conditional `IC-Light` / `LBM` relighting + full-res linear-light smartphone tone/HDR science.
3. **Physically Ordered Optics & CMOS Sensor Physics**: Depth-aware optical falloff (`Depth Anything V2`), sub-pixel radial MTF & lateral CA, linear-light Poisson+Gaussian shot/read noise *before* ISP chroma denoising and 4:2:0 JPEG/HEIC encoding.
