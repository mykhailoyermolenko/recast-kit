# RecastKit

[![tests](https://img.shields.io/github/actions/workflow/status/mykhailoyermolenko/recast-kit/ci.yml?branch=main&label=tests&style=flat-square)](https://github.com/mykhailoyermolenko/recast-kit/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.12%2B-blue?style=flat-square)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)

**A CPU-only checker that tells you what gives an AI clip away, and a SCAIL-2 pipeline that resumes after Colab disconnects.**

We built both while running SCAIL-2 character replacement on 14 handheld phone clips. The engine did the rendering. The checker is how we tested the popular fixes for the "AI look" (add grain, denoise, interpolate to 30 fps) against real phone video. Most of them backfired on our clip.

| If you want to | Use | You need |
| :-- | :-- | :-- |
| Score a clip on five tells (added grain, plastic skin, hair shimmer, softness, low frame rate), or see whether a filter helped | `recast tells`, `recast eval` | Python 3.12+, FFmpeg, any CPU |
| Replace the person in real footage with your own character | The SCAIL-2 engine | An NVIDIA A100 80 GB (we ran ours on Colab) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/noise-floor-dark.svg">
  <img alt="Chart of noise floor, one square per measurement. Outlined squares are the real phone clips: iPhone 0.00 and Android 0.76. Filled squares are the AI clip: 0.69 untouched, Phone Native presets at 0.47, 0.65, 0.77 and 0.83, Camera Forensic Realism presets from 0.85 to 0.98, and CamSim v2 presets from 0.84 to 1.27. 10 of the 12 presets sit above 0.76." src="assets/readme/noise-floor-light.svg" width="840">
</picture>

Each filled square is the same AI clip, untouched or after one of 12 finishing presets; the outlined squares are our two phone clips, which set the shaded range. The untouched clip sat inside that range at 0.69, and 10 of the 12 presets landed in the hatched zone, which `recast tells` flags as over-noisy.

## What we found

We ran 12 finishing presets from three open-source tools on one AI clip, then measured every result against two real phone clips. The main number is the noise floor: how much noise sits in the flattest parts of the frame.

- The AI clip already sat inside the phone range. Its noise floor was 0.69; the iPhone clip measured 0.00 and the Android clip 0.76.
- 10 of the 12 presets pushed it above the Android clip, to between 0.77 and 1.27.
- Of the 12, only a plain 4 Mbps H.264 encode with every filter off stayed in the phone range with the face detail intact (1.00×).

We also measured two common fixes on the same clip:

- Denoising with `hqdn3d` until the noise matched a phone cost 29% of the face detail.
- Round-tripping 16 → 30 → 16 fps through FFmpeg's `minterpolate` cost 34%.
  <!-- TODO before publishing: add the minterpolate round-trip row (face 0.66x, SSIM 0.933) to benchmarks/realism/full-scorecard.json, or drop this bullet. -->

Measure your clip before you add grain. It may already have enough.

The presets came from [Phone Native](https://github.com/konradre/video-production-skills), [CamSim v2](https://github.com/FLi79Za/comfyui_camsim2) and [Camera Forensic Realism](https://github.com/MONKEYFOREVER2/ComfyUI-CameraForensicRealism), run unmodified. Camera Forensic Realism's color grade looked best to us; the trouble starts when grain goes onto a clip that already has phone-level noise. The method, all 12 results and the raw scorecards are in the [benchmark report](docs/REALISM_BENCHMARK.md).

## Check a clip on your CPU

You need Python 3.12 or newer and FFmpeg, with `ffmpeg` and `ffprobe` on your PATH.

```bash
pip install "recast-kit[eval] @ git+https://github.com/mykhailoyermolenko/recast-kit.git"
recast tells your_clip.mp4
```

A 5-second 720p clip takes about 3 seconds on an 8-core laptop, and 1080p about three times as long. Pass several files to compare them in one table. Here's the output for the two small test clips in [`hf_space/samples/`](hf_space/samples/):

```text
clip                          fps    hf%    skin   hair   band  floor   kbps  verdict
-------------------------------------------------------------------------------------
sample_overgrained_ai.mp4      30  75.2%  0.0300   0.98  0.049   7.57   3056  OVER-NOISY (GRAIN TELL)
sample_clean_phone.mp4         30   8.8%  0.0177   0.33  0.460   0.00     57  IN REAL-PHONE BAND
```

The same checker also runs in your browser as a [free Hugging Face Space](hf_space/), no install needed. It reads the first 8 seconds of each clip.

<!-- scripts/deploy_hf_space.py rewrites the hf_space/ link above to the live Space URL. Deploy before the repo goes public. -->

### Reading the output

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/checks-dark.svg">
  <img alt="Illustration: five copies of a vertical frame with a person near the top, one per check. fps comes from the stream header. hf% uses the whole frame. skin uses skin-colored pixels in the face box, default 0.22,0.78,0.06,0.42. hair measures flicker between frames in the hair box, default 0.14,0.86,0.02,0.26. floor uses the flattest 8×8 blocks of a full-resolution crop from the center." src="assets/readme/checks-light.svg" width="840">
</picture>

Illustration of where each check looks on a vertical frame. The numbers under `--face` and `--hair` are the default boxes, as x0,x1,y0,y1 fractions of the frame.

| Column | What it measures | Flagged when |
| :-- | :-- | :-- |
| `fps` | Frame rate | Below 23.5. SCAIL-2 and other Wan-based models render at 16 fps by default. |
| `hf%` | How much of the frame has fine, sharp edges | Below 3%: soft or upscaled |
| `skin` | Fine texture on the face | Below 0.006: smooth, plastic-looking skin |
| `hair` | How much hair detail flickers between frames | Above 1.15: shimmering hair |
| `floor` | Noise in the flattest 8×8 blocks, at full resolution | Above 0.76: noisier than our Android clip, usually from added grain |
| `band`, `kbps` | Gradient banding and bitrate | Reported only |

The verdict shows one category, in priority order: noise, then frame rate, then texture and motion. `--json` saves every flag with the raw numbers. `IN REAL-PHONE BAND` means nothing was flagged; a check that can't run (skin, when there's no face in the box) is skipped and shows a dash. None of the checks look at hands, eyes or how people move, so watch the clip at full size before you call it done.

### See whether a filter helped

Give `recast eval` the original and the finished version of the same clip:

```bash
recast eval --src original.mp4 --cand finished.mp4 --json result.json
```

Read `face sharp` first. `x0.71` means the filter kept 71% of the face detail, which is what `hqdn3d` did in our test. `eval` also reports SSIM, PSNR, color shift (Oklab ΔE), the noise floor before and after, shimmer and blockiness. It doesn't check that the two clips line up, so give it the same length and resolution.

To look at the difference yourself, `recast compare` renders a synced side-by-side, or 1:1 crops of the face or hair:

```bash
recast compare --files original.mp4 finished.mp4 --labels original finished --layout face --out face-crop.mp4
```

## Replace a character with SCAIL-2 (A100 80 GB)

[SCAIL-2](https://github.com/zai-org/SCAIL-2) is an open 14B character-animation model. In replacement mode it swaps the person in a real video for a character from a reference image. RecastKit runs it as a command-line batch, on Colab or your own A100. Each of these came out of our 14-clip batch:

- **A dropped session costs one window.** Each finished window is saved losslessly, with a SHA-256 hash chain. Run the same command again and it picks up at the next unrendered window. A fatal CUDA error gets one automatic restart.
- **The LightX2V speed LoRA loads in full.** Its I2V checkpoint holds 488 LoRA pairs plus 285 standalone `.diff` tensors that pair-based loaders skip, which softened hair in our runs. RecastKit counts both and stops if either number is off.
- **The original actor doesn't ghost through on the last frame.** Fixed 81-frame windows left one of our clips with a final window of 5 history frames, 1 real frame and 75 copies, and the source actor showed through. With `--adaptive-windows`, RecastKit picks 81, 85 or 89 frames per window to avoid that.
- **A person approves every release.** When a render finishes, RecastKit checks only the file itself: duration, size, decode and audio sync. The clip then waits for review, and publishing it needs an approval record tied to the file's SHA-256.
- **It can pause before your Colab compute units run out**, if you give it your balance and burn rate.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/resume-dark.svg">
  <img alt="Illustration of a resumed run. First run: windows 1 to 3 are saved, the session drops during window 4, and windows 5 and 6 never start. Same command again: windows 1 to 3 are checked and skipped, and windows 4 to 6 are rendered." src="assets/readme/resume-light.svg" width="840">
</picture>

Illustration of a resumed run. Each window is saved the moment it finishes, so after a disconnect the same command checks the saved windows, skips them and renders the rest.

If you run SCAIL-2 in ComfyUI or from the upstream repo, match the reference image to each shot's pose, framing and scale anyway. On our close-up, that removed a phantom sleeve that 40 sampling steps and the official DPO LoRA didn't. The [field notes](docs/FIELD_NOTES.md) cover four more lessons like this one.

### What you need

| Requirement | Details |
| :-- | :-- |
| GPU | NVIDIA A100 80 GB. Setup refuses any card that isn't an A100, and rendering needs the 80 GB model. |
| Memory and disk | 60 GiB of RAM and about 118 GiB of free disk |
| Software | Python 3.12 and FFmpeg |
| Weights | `recast setup` downloads and verifies them. The gated SAM 3 weights need a Hugging Face token, or pass `--skip-sam3` and bring your own masks. |
| Your inputs | Source clips, a character profile ([example](examples/demo-character.json)) and its reference images |
| Output | Rendered at 512×896 (9:16) or 512×704 (3:4), then scaled back to the source size. Landscape clips get letterboxed. |
| Audio | Stream-copied from the source when the container allows, otherwise re-encoded to AAC |
| Time | Minutes per window with the 8-step `fast` profiles, about 10× that with the 40-step `hero` profiles. `recast modernize studio-budget` estimates compute units up front. |

<!-- TODO before publishing: measure minutes per window at 512×896 on an A100 80 GB and put the number in the Time row. -->

### Run it

The quickest start is the [Colab notebook](https://colab.research.google.com/github/mykhailoyermolenko/recast-kit/blob/main/notebooks/RecastKit_Colab.ipynb). It installs everything, keeps weights and checkpoints on your Google Drive and renders the batch. After a disconnect, run the cells again; the windows already saved on Drive are kept. On your own A100, follow the [runbook](docs/MODERNIZATION.md) and point `--repo`, `--work` and `--cache` away from the Colab defaults under `/content`.

<details>
<summary>The full command sequence</summary>

```bash
# 1. Once per runtime: pinned SCAIL-2 code and weights, checked by SHA-256
recast setup --cache /content/drive/MyDrive/recast-kit/models
recast modernize adapters --paths reports/model-paths.json \
  --cache /content/drive/MyDrive/recast-kit/adapters --name t2v --name relight

# 2. Plan the batch (any machine): clips in inputs/, reference images in refs/
recast inventory --source inputs --character my-character.json --manifest manifest.json
recast modernize manifest --from manifest.json --profile fast-relight \
  --adaptive-windows --output run.json

# 3. Render. If the session drops, run the same command again.
#    Add --max-windows 1 --phase render to test a single window first.
bash scripts/run-modernized-colab.sh --manifest run.json --source inputs --refs refs \
  --paths reports/model-paths.json \
  --checkpoint /content/drive/MyDrive/recast-kit/checkpoints --output /content/release

# 4. Each render waits as candidate.mp4 under <checkpoint>/candidates/<job_id>/.
#    Watch it, record your decision, then publish it.
recast modernize review --candidate candidate.mp4 --decision accept \
  --notes "Watched in full: seams, hands, audio sync" --output review.json
recast modernize release --manifest run.json --job <job_id> --candidate candidate.mp4 \
  --review review.json --output final/
```

</details>

## Limits

- Our phone range comes from two clips, one iPhone and one Android. Texture depends on the scene, so measure a real clip from a similar scene before you tune a production preset to our numbers.
- Skin and hair are measured inside fixed boxes placed for a vertical clip with the face near the top. For other framing, pass `--face`, `--hair` and `--wall` as fractions of the frame (`x0,x1,y0,y1`).
- SSIM means little on retimed or shaky clips. Judge those on texture, shimmer and 1:1 crops.
- `recast tells` measures five properties of a clip. It can't tell whether a clip was generated, so don't use it as an AI detector.
- The engine is beta. The test suite checks its recovery and release logic on CPU, without the real models. Our GPU runs have all been on Colab A100 80 GB.
  <!-- TODO before publishing: confirm this packaged version has finished a full GPU run, and say so here if it hasn't. -->

## Responsible use

The engine replaces people in real video. Use footage you own or are licensed to use, get consent from anyone whose face or performance you replace, and label the results as AI-generated when you share them. RecastKit is made for fictional characters, indie VFX, authorized actor or stunt replacement, and research. The checker is for finishing and QC; don't use it to pass generated footage off as real.

## Docs

- [Realism benchmark](docs/REALISM_BENCHMARK.md): the 12-preset sweep, method and raw scorecards
- [Field notes](docs/FIELD_NOTES.md): five lessons from the SCAIL-2 batch
- [Runbook](docs/MODERNIZATION.md): Colab and self-hosted runs, recovery and release
- [Pipeline walkthrough](https://mykhailoyermolenko.github.io/recast-kit/): an interactive map of the engine
- [Roadmap](docs/ROADMAP.md): open problems, from other backbones to faster inference
- [AGENTS.md](AGENTS.md): a code map for AI coding agents

## Contributing

The 150+ tests run on CPU in about 30 seconds:

```bash
git clone https://github.com/mykhailoyermolenko/recast-kit && cd recast-kit
pip install -e ".[eval,dev]" && pytest -q
```

The most useful contribution right now is a measurement of real phone footage. Run `recast tells --json phone.json your_phone_clip.mp4` on a few seconds of video you shot yourself, then post the JSON in a [benchmark submission](https://github.com/mykhailoyermolenko/recast-kit/issues/new?template=benchmark_submission.md) with the phone model and the kind of scene. The rest is in [CONTRIBUTING.md](CONTRIBUTING.md).

## License and credits

RecastKit's code is MIT. The models it runs and the tools it benchmarks keep their own licenses, and RecastKit ships no model weights ([NOTICE](NOTICE)). The noise-floor probe builds on `phone_texture_probe.py` from [konradre/video-production-skills](https://github.com/konradre/video-production-skills).
