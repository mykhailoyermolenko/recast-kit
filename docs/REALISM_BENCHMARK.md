# Realism Benchmark Report (12 Presets × 3 Finishing Repos)

We evaluated three popular classical phone-realism finishing repositories unmodified on one shared evaluation ruler (`src/recast_kit/realism/evaluate.py` + `probe.py`) under one strict output contract (`576×1024`, `16 fps`, H.264 High `yuv420p`, BT.709, AAC, `faststart`):

1. **Phone Native** (`konradre/video-production-skills`, MIT) — FFmpeg AWB drift, exposure micro-drift, handheld wobble, noise/denoise, phone-class H.264 encode.
2. **CamSim v2** (`FLi79Za/comfyui_camsim2`, MIT) — Exposure solver, ISO-linked sensor noise, CA, vignette, EXIF.
3. **Camera Forensic Realism** (`MONKEYFOREVER2/ComfyUI-CameraForensicRealism`, MIT) — Linear-light WB, Reinhard tone mapping, Durand log-luminance local HDR, Oklab skin-protected vibrance, detail, and grain.

Raw sanitized machine-readable scorecards are checked into:
- [`benchmarks/realism/presets-scorecard.json`](../benchmarks/realism/presets-scorecard.json)
- [`benchmarks/realism/full-scorecard.json`](../benchmarks/realism/full-scorecard.json)
- [`benchmarks/realism/real-phone-band.json`](../benchmarks/realism/real-phone-band.json)

---

## Reference Phone Band (Measured Genuine Smartphone Exports)

| Sample | Dead-Flat 8×8 (%) | Noise Floor | Median Block SD |
| :--- | ---: | ---: | ---: |
| iPhone reference export | 59.12% | `0.00` | `0.72` |
| Android reference export | 2.28% | `0.76` | `4.33` |
| **Untouched AI Baseline (16 fps)** | **2.18%** | **`0.69`** | **`4.13`** |

> The untouched AI clip already sits inside the genuine phone texture range (`0.00–0.76` noise floor).

---

## 12-Preset Sweep Results

| Preset | SSIM | Oklab ΔE | Skin ΔE | Face Sharpness | Dead-Flat % | Noise Floor | In Phone Floor (`≤ 0.76`)? | Bitrate (kbps) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **`pn-a-encode` (bare 4 Mbps encode)** | **0.987** | **0.79** | **0.81** | **1.00×** | **3.10%** | **`0.65`** | **Yes** | 4,391 |
| `pn-d-phonefile` (encode + light denoise) | 0.905 | 2.15 | 1.81 | 0.83× | 3.25% | `0.47` | Yes | 2,692 |
| `pn-b-micro` | 0.984 | 1.23 | 1.12 | 0.99× | 0.83% | `0.77` | Borderline | 4,342 |
| `pn-c-handheld` | 0.904 | 2.30 | 1.87 | 0.92× | 0.46% | `0.83` | No | 4,227 |
| `camsim-a-grain` | 0.985 | 0.58 | 0.68 | 0.98× | 1.74% | `0.84` | No | 4,534 |
| `camsim-b-subtle` | 0.975 | 1.75 | 1.03 | 0.89× | 0.12% | `1.08` | No | 6,078 |
| `camsim-c-balanced` | 0.929 | 2.35 | 1.24 | 1.22× | 0.02% | `1.27` | No | 10,044 |
| `camsim-d-generic` | 0.921 | 1.86 | 1.02 | 1.30× | 0.02% | `1.26` | No | 10,585 |
| `cfr-a-neutral-light` | 0.982 | 1.99 | 1.12 | 1.30× | 1.42% | `0.85` | No | 4,359 |
| `cfr-b-standard` | 0.976 | 2.35 | 1.55 | 1.53× | 0.58% | `0.98` | No | 4,819 |
| `cfr-c-natural-full` | 0.971 | 3.24 | 1.68 | 1.52× | 0.22% | `0.96` | No | 4,911 |
| `cfr-d-amber` | 0.977 | 2.45 | 1.82 | 1.57× | 0.71% | `0.97` | No | 4,601 |

### Additional Controlled Arms (`full-scorecard.json`)

- **`pn-primary` (`hqdn3d 4`, 1.5 Mbps)**: `dead-flat 4.69%`, `floor 0.41`, but **`face sharpness 0.71×` (−29% detail destroyed)**.
- **`minterpolate` 16 → 30 → 16 fps round-trip**: `SSIM 0.933`, **`face sharpness 0.66×` (−34% edge energy destroyed)**.
- **`camsim-strong` (ISO 800)**: `SSIM 0.528`, `noise floor 5.02` — catastrophic over-grain failure.
- **`cfr-subtle` → `phone-native` (4 Mbps, no denoise)**: `ΔE 2.76`, `face sharpness 1.34×`, `floor 0.87` — best warm iPhone HDR grade when paired with a clean phone encode.

---

## Honest Limitations

- Texture bands are scene-dependent (a flat painted wall has high `dead-flat %`; a cluttered room has low `dead-flat %`). Always probe genuine reference clips from a matching scene class via `--reference-band` when tuning production presets.
- SSIM is invalid for camera-shaken or retimed clips (sub-pixel offsets shift alignment); judge those on texture band, temporal shimmer, and 1:1 visual crops.
- Classical filters can make the container and color grade read like a real phone file — they cannot hallucinate real skin pores or fix generative hair morphing.
