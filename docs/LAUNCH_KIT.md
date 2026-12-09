# RecastKit Viral Launch Copy Pack

Ready-to-post launch kit designed for a **synchronized Tuesday or Wednesday morning (08:30–10:00 US Eastern Time)** drop across Hacker News, Reddit, X/Twitter, AI newsletters, and YouTube creators.

*(Replace `<HF_SPACE_URL>` once the live Hugging Face Space URL is finalized.)*

---

## 1. Hacker News — `Show HN`

**Title (humble, technical, concrete):**
> `Show HN: RecastKit – Crash-safe SCAIL-2 character replacement + zero-GPU "AI tells" ruler`

**URL:** `https://github.com/mykhailoyermolenko/recast-kit`

**Immediate First Comment (post within 60 seconds):**
> Hi HN — I built RecastKit after trying to run open-weight 14B video character replacement (SCAIL-2 / Wan) across 14 real handheld phone videos without ComfyUI spaghetti.
>
> Four things broke that weren't in any README or tutorial:
>
> 1. **Every default "AI realism" grain filter made our footage *less* like a real phone.** We benchmarked 12 presets across 3 popular finishing repos (`Phone Native`, `CamSim v2`, `Camera Forensic Realism`) against real smartphone clips. Raw AI video was already inside the real-phone 8×8 texture band (`noise floor 0.69` vs Android `0.76`). Every grain preset overshot the ceiling (`1.08–5.02`), `hqdn3d` wiped 29% of face detail, and FFmpeg `minterpolate` 16→30fps destroyed 34% of face edges. A bare 4 Mbps phone-class H.264 encode with all filters off ranked #1.
> 2. **Fixed 81-frame tail padding ghosted the original actor onto the last frame.** When a 158-frame clip padded out to 233 frames, window 3 had 1 real frame + 75 cloned static end frames, triggering source-actor double exposure. Adding adaptive window sizing (`{81, 85, 89}`) fixed it cleanly.
> 3. **Naive LoRA loaders silently dropped 285 unpaired `.diff` tensors** in LightX2V's I2V step-distill checkpoint (488 standard LoRA pairs + 285 direct deltas), softening hair/texture.
> 4. **Colab disconnects + OOM + global `decord` bridge crashes.** We instrumented the official pinned sampler to commit lossless RGB + exact decoded history tails + chained SHA-256 hashes per window so runs resume mid-clip, load the 14B DiT on `meta` in BF16 (`assign=True`) with T5-on-CPU to fit 309 frames at 768×1344 on one 80 GB A100, and isolate `decord`'s torch bridge before SAM runs.
>
> Since most people don't have an 80 GB A100 open right now, we also packaged the zero-GPU CPU realism ruler (`pip install "recast-kit[eval]" && recast tells your_clip.mp4`) and a free CPU web demo on Hugging Face Spaces (`<HF_SPACE_URL>`) so you can test any Kling/Veo/Sora/Wan/SCAIL clip in ~5 seconds.
>
> Everything has 150+ CPU tests exercising real FFmpeg streams (MIT licensed). Happy to answer questions about the ablations, memory layout, or where 14B video character replacement still hits a wall.

---

## 2. Reddit — `r/comfyui` & `r/StableDiffusion` (Myth-Busting Visual Angle)

**Title:**
> `We benchmarked 12 "AI realism" presets (Phone Native, CamSim v2, CameraForensicRealism) + SCAIL-2 ablations on real handheld video — every default grain filter overshot real phone noise. Open-sourced the 5-second CPU checker & crash-proof runner.`

**Image attachment:** `assets/realism-myth-chart.png`

**Body:**
> I kept seeing the same advice for making AI video look phone-captured ("add sensor grain", "denoise to match phone compression", "run `minterpolate` to 30fps", "bump SCAIL-2 to 40 steps"). Before baking that into a batch pipeline, we measured all of it on one quantitative ruler against real smartphone footage:
>
> - **Grain myth:** Raw AI video already landed at `noise floor 0.69` (real Android export: `0.76`). Every default grain preset pushed it *above* the real-phone ceiling (`1.08–5.02`).
> - **Winner of 12 presets:** A bare 4 Mbps phone-class H.264 encode with **all filters off** (`SSIM 0.987`, `face detail 1.00×`, `noise floor 0.65`).
> - **Detail killers:** `hqdn3d 4` wiped **29%** of face detail; FFmpeg `minterpolate` 16→30fps wiped **34%** (`0.66×`) and warped hands/hair.
> - **SCAIL-2 surprises:** 40-step Base CFG5 made close-ups *worse* than 8-step fast; the real fix for phantom limbs was pose-matched reference construction + loading all `488` LoRA pairs + `285` unpaired `.diff` weights that standard LoRA loaders drop.
>
> I cleaned up and MIT open-sourced both tools:
> - **Free no-GPU web demo** (drop any Kling/Veo/Wan/SCAIL clip): `<HF_SPACE_URL>`
> - **GitHub repo** (CPU realism ruler + crash-resumable SCAIL-2 Colab/A100 engine, 150+ CPU tests): `https://github.com/mykhailoyermolenko/recast-kit`

---

## 3. Reddit — `r/LocalLLaMA` (Systems & Inference Engineering Angle)

**Title:**
> `Fitting 309-frame 768×1344 14B video character replacement (SCAIL-2) on one 80GB A100 without ComfyUI: zero-copy meta-device BF16, 285 missing adapter deltas, and crash-proof window journaling (MIT)`

**Body:** Focus on the systems lessons (`meta` BF16 `assign=True` + RoPE rebuild, T5-on-CPU + resident VAE/CLIP/T5 `ConditioningCache`, skipping null-prompt encoding at CFG ≤ 1.0, lossless RGB window-by-window SHA-256 journaling, and 150+ CPU FFmpeg tests). Link to GitHub + Interactive Walkthrough.

---

## 4. X / Twitter Thread (5 Posts)

1. **Hook + `assets/realism-myth-chart.png`**:
   > We tested 12 popular "AI video realism" presets across 3 open-source repos against genuine smartphone video.
   >
   > Every single default grain filter made the clip *statistically less like a real phone*.
   >
   > The #1 winner? A bare 4 Mbps H.264 encode with every filter turned OFF. 🧵👇
2. **Detail killers + `assets/demo-ablation-strip.gif`**:
   > Two other myths that collapsed under measurement:
   > • FFmpeg `minterpolate` 16→30fps wiped 34% of face edge energy and warped fingers
   > • `hqdn3d` denoising wiped 29% of face detail
   > • In SCAIL-2, pose-matched references + adaptive `{81,85,89}` windows beat 40-step CFG5 & DPO
3. **Instant free demo + `assets/tells-terminal.gif`**:
   > Built a zero-GPU "AI Video Tells" ruler you can run on ANY Kling / Veo / Sora / Wan / SCAIL clip in 5 seconds:
   >
   > Free web demo (no install): `<HF_SPACE_URL>`
   > Or locally: `pip install "recast-kit[eval]" && recast tells clip.mp4`
4. **The production engine**:
   > Also open-sourced the full crash-safe SCAIL-2 engine behind it (no ComfyUI spaghetti):
   > • Window-by-window lossless RGB + SHA-256 resume
   > • Zero-copy meta-device BF16 loader (309 frames @ 768×1344 on 1× A100)
   > • Fuses all 488 LoRA pairs + 285 unpaired `.diff` deltas
   > • 150+ local CPU tests
5. **CTA**:
   > MIT licensed, zero model weight bloat, interactive architecture walkthrough live on GitHub Pages:
   >
   > Repo: https://github.com/mykhailoyermolenko/recast-kit
   > Walkthrough: https://mykhailoyermolenko.github.io/recast-kit/

---

## 5. Direct Press / Newsletter / YouTuber Story Pitch (5-Line Email / DM)

**Targets:** *TLDR AI*, *Console.dev*, *AlphaSignal*, *Ben's Bites*, *Python Weekly*, *Latent Space*, and ComfyUI / AI-video YouTube creators.

> **Subject:** Data story + free tool: We benchmarked 12 AI video "realism" filters — every grain preset failed
>
> Hey [Name],
>
> Quick concrete finding your readers/viewers might love: we measured 12 presets from 3 popular AI realism repos (`Phone Native`, `CamSim v2`, `CameraForensicRealism`) against real smartphone footage. Every default grain preset overshot real phone noise (`1.08–5.02` vs `0.43–0.76`), `minterpolate` destroyed 34% of face detail, and a bare 4 Mbps phone encode with all filters off ranked #1.
>
> We open-sourced both the zero-GPU 5-second "AI Video Tells" checker (free web Space here: `<HF_SPACE_URL>`) and the crash-resumable SCAIL-2 character-replacement engine behind it: https://github.com/mykhailoyermolenko/recast-kit (MIT, 150+ CPU tests, charts ready to embed in `assets/`).
>
> Happy to share raw JSONs or answer any technical questions!
