<p align="center">
  <img src="assets/hero-banner.png" alt="RecastKit — Measure AI video realism and replace characters without ComfyUI crashes" width="100%" />
</p>

<h1 align="center">RecastKit</h1>

<p align="center">
  <strong>We tested 12 "AI realism" presets. Every default grain filter made the video <em>less</em> real.</strong><br/>
  Drop any AI video into our free 5-second checker to see why it still looks fake — or run crash-proof SCAIL-2 character replacement without ComfyUI spaghetti.
</p>

<p align="center">
  <a href="hf_space/"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Free%20Web%20Demo-Gradio%20%2F%20HF%20Space-ff9d00?style=for-the-badge" alt="Gradio / Hugging Face Space Web Demo" /></a>
  <a href="https://colab.research.google.com/github/mykhailoyermolenko/recast-kit/blob/main/notebooks/RecastKit_Colab.ipynb"><img src="https://img.shields.io/badge/Open%20in%20Colab-A100%20Engine-f9ab00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab" /></a>
</p>

<p align="center">
  <a href="https://github.com/mykhailoyermolenko/recast-kit/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/mykhailoyermolenko/recast-kit/ci.yml?branch=main&label=CI%20%28150%2B%20CPU%20tests%29&style=flat-square" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="MIT License" /></a>
  <a href="https://mykhailoyermolenko.github.io/recast-kit/"><img src="https://img.shields.io/badge/Interactive-Pipeline%20Walkthrough-a855f7?style=flat-square" alt="Interactive Pipeline Walkthrough" /></a>
</p>

---

### 1. Why most "AI realism" advice backfires

<p align="center">
  <img src="assets/realism-myth-chart.png" alt="Empirical benchmark: Noise floor vs real-phone band and face detail retention across 12 presets" width="100%" />
</p>

> **What you're looking at:** We ran 12 presets from 3 popular finishing repos (`Phone Native`, `CamSim v2`, `Camera Forensic Realism`) against genuine smartphone video on one ruler.
> **Left:** The green band is real phone noise (`0.43–0.76`). Every default grain preset overshoots it (`1.08–5.02`).
> **Right:** Face-detail retention (`1.00×` = untouched original). FFmpeg `minterpolate` wipes **34%** of face edges (`0.66×`) and `hqdn3d` wipes **29%** (`0.71×`). The #1 winner? **A bare 4 Mbps phone-class H.264 encode with every filter OFF** (`SSIM 0.987`, `1.00×` face detail, dead-center inside the real-phone band).

| Popular Tip | Measured Reality | What Actually Worked |
| :--- | :--- | :--- |
| **"Add grain to hide AI"** | Blew past real phone noise (`1.08–5.02` vs `0.43–0.76`) | **Bare 4 Mbps H.264 phone encode** (all filters off) |
| **"Denoise + `minterpolate` 30fps"** | Melted **29%–34%** of face & hair detail | Zero denoise + native 30 fps or `GIMM-VFI` |
| **"Run 40-step CFG5 / extra SAM composite"** | Drifted lighting & clipped flyaway hair borders | **Pose-matched refs** + all `488+285` adapter deltas |

---

### 2. Check *any* AI video in 10 seconds (No GPU)

Works on **Kling, Veo, Sora, Wan, Runway, or SCAIL-2** clips — run the **[Gradio Web Demo / HF Space](hf_space/)** (free CPU) or locally in 10 seconds:

```bash
pip install "git+https://github.com/mykhailoyermolenko/recast-kit.git#egg=recast-kit[eval]"
recast tells your_clip.mp4
```

<p align="center">
  <img src="assets/tells-terminal.gif" alt="Running recast tells in the terminal to score AI video tells in 3 seconds" width="90%" />
</p>

> **Reading the GIF:** In ~3 seconds on CPU, `recast tells` scores **sharpness (`hf%`)**, **plastic vs. real skin (`skin`)**, **frame-to-frame hair shimmer (`hair`)**, **flat gradient steps (`band`)**, and **native 8×8 noise floor (`floor`)**, then prints an instant verdict against the real-phone capture band.

---

### 3. Replace characters in real video without ComfyUI crashes

<p align="center">
  <img src="assets/demo-ablation-strip.gif" alt="Three-panel visual fix comparison: pose-matched reference, adaptive window tail, and 1:1 realism crop" width="98%" />
</p>

> **What the 3 animated panels show:**
> **Left:** Generic arms-down reference causes a phantom limb artifact → pose-matched reference aligns geometry cleanly.
> **Center:** Fixed 81-frame tail padding (75 cloned end frames) ghosts the source actor on the final frame → adaptive `{81, 85, 89}` windows remove tail double-exposure.
> **Right:** 1:1 inspection comparing untouched render vs. overshot grain filter (`floor 1.30`) vs. clean 4 Mbps phone encode (`floor 0.65`).

- **Crash-proof Colab / A100 runs** — commits lossless RGB + exact decoded history tails + chained SHA-256 hashes after every window; reconnect and resume mid-clip.
- **No silent quality drops** — zero-copy BF16 `meta`-device loader (fits 309 frames at `768×1344` on one 80 GB A100), fuses all `488` LoRA pairs + `285` unpaired `.diff` deltas, and preserves exact source audio.
- **Built for shipping, not demos** — linear-light compositing, exposed-actor guard, SHA-256 human review gate, and **150+ local CPU tests**.

```bash
recast inventory --source ./clips --character examples/demo-character.json --manifest manifest.json
recast modernize manifest --from manifest.json --profile fast-relight --adaptive-windows --output run.json
recast modernize run --manifest run.json --paths model-paths.json --checkpoint ./checkpoints --output ./release
```

---

### Explore Further

**[Interactive Pipeline Walkthrough (Web)](https://mykhailoyermolenko.github.io/recast-kit/)** · **[5 Production Field Notes](docs/FIELD_NOTES.md)** · **[Full 12-Preset Benchmark](docs/REALISM_BENCHMARK.md)** · **[Colab / v2 Runbook](docs/MODERNIZATION.md)** · **[Open R&D Roadmap](docs/ROADMAP.md)**

<sub>**Responsible Use:** Intended strictly for fictional characters, indie VFX, authorized actor/stunt replacement, and research. Every deliverable carries SHA-256 provenance and requires human approval before release. **License:** MIT ([LICENSE](LICENSE) · [Third-Party Notices](NOTICE)).</sub>
