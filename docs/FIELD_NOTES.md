# Production Field Notes: 5 Lessons from Running 14B Video Character Replacement

Everything in RecastKit exists because something broke on real handheld video.
These notes summarize the controlled ablations we ran across 14 handheld clips (186.4 s of source footage) and 12 finishing presets — specifically highlighting what **failed** so other engineers don't burn GPU hours repeating dead ends.

---

## Lesson 1: Most "AI Realism" Grain Filters Make Video *Less* Real

Before building any post-processing layer, we benchmarked 3 popular open-source finishing pipelines (**Phone Native**, **CamSim v2**, and **Camera Forensic Realism** — 12 fixed presets) on one quantitative ruler against genuine smartphone video (`benchmarks/realism/real-phone-band.json`).

**What surprised us:**
1. **The raw AI clip was already inside the real-phone texture band.**
   - Raw AI clip: `dead-flat 2.18%`, `noise floor 0.69`, `median block sd 4.13`.
   - Genuine Android phone export: `dead-flat 2.28%`, `noise floor 0.76`, `median block sd 4.33`.
2. **Every default "add grain" preset overshot the real-phone ceiling.**
   - CamSim v2 subtle/primary/strong pushed the noise floor to `1.08 / 1.30 / 5.02` (vs `0.76` ceiling).
   - Phone Native's heavy preset pushed noise floor to `1.49`.
3. **The #1 winner across all 12 presets was a bare 4 Mbps phone-class H.264 encode with all filters OFF.**
   - `pn-a-encode`: `SSIM 0.987`, `Oklab ΔE 0.79`, `face sharpness 1.00×`, `dead-flat 3.10%`, `noise floor 0.65`, `median sd 4.09` — dead-center inside the real-phone band with zero face-detail loss.
4. **Denoising to hit statistical targets hurts human realism.**
   - `hqdn3d 4` matched compression statistics (`dead-flat 4.69%`, `floor 0.41`), but wiped out **29% of face high-frequency energy** (`0.71×`) and melted hair strands at 1:1.

**Takeaway:** Classical finishing can make the *file container* and color grade plausible (`Camera Forensic Realism Natural 0.70` → clean `4 Mbps` encode), but it cannot synthesize skin pores or hair strands that the diffusion generator never drew.

---

## Lesson 2: FFmpeg `minterpolate` 16 → 30 fps Destroys 34% of Face Detail

16 fps cadence is the loudest perceptual tell in video diffusion. We tested FFmpeg motion-compensated interpolation (`minterpolate=mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=fdiff`) by round-tripping 16 → 30 → 16 fps and comparing against the untouched 16 fps render:

- **SSIM dropped to `0.933`**
- **Face edge energy dropped to `0.66×` (−34% loss)**
- Fast hand and hair motion visibly warped fingers and strands.

**Takeaway:** Don't hide 16 fps behind `minterpolate`. Either render natively at 30 fps (supported via `native30` / `fast-native30` profiles) or run a dedicated neural interpolator after releasing diffusion VRAM (RecastKit ships a clean `GIMM-VFI` adapter in `scripts/modernization_models.py`).

---

## Lesson 3: More Steps (`Base40 CFG5`) & DPO Alone Didn't Fix Artifacts — Reference Geometry Did

On a `768×1344` close-up clip, our initial generic arms-down character reference produced a phantom extra sleeve behind a raised arm:

- **Doubling fast steps (`8 → 16`)**: ~2× GPU cost, no decisive fine-texture improvement.
- **Unaccelerated official `Base40` (`40 steps, CFG 5, shift 3`, no fast LoRA)**: Worse — drifted framing, lighting, and eye realism.
- **Official Bias-Aware DPO LoRA alone**: Verified all 400 LoRA pairs (`800` tensors); phantom sleeve persisted and leaked a source wrist accessory.
- **Source-person self-reconstruction control** (frame-0 reference of the original actor): Geometry stayed intact, proving resolution and masks were not the root cause.
- **Pose-matched character reference** (same seed, prompt, sampler, mask, resolution): Phantom sleeve vanished completely and hand/head motion tracked cleanly.

**Takeaway:** In SCAIL-2, **reference construction (pose, framing, and scale match)** is a stronger quality lever than raw step count.

---

## Lesson 4: Three Silent Engineering Traps in Official 14B Pipelines

1. **The 75-Frame Tail Double-Exposure Bug (`81/5` fixed windows):**
   When a 158-frame clip is padded to `81 + 76 × 2 = 233` frames, the third window has 5 history frames + **1 real frame + 75 cloned static end frames**. That degenerate tail caused source-actor double exposure on the final valid frame (`frame 157`), even with verified accurate masks.
   **Fix:** Adaptive window length selection (`{81, 85, 89}` in `pipeline_v2.py:select_window_length`) fit 158 frames into two clean `85/5` windows (`165` padded frames), removing the double exposure completely.
2. **285 Silently Dropped Adapter Deltas:**
   LightX2V's `I2V` step-distill checkpoint contains **488 standard LoRA matrix pairs + 285 direct/unpaired `.diff` / `.diff_b` tensors** (and `T2V` contains `405` pairs + `243` direct deltas). Naive LoRA loaders silently skip the unpaired deltas — visibly softening hair and detail. Meanwhile, `T2V`'s `diffusion_model.patch_embedding.diff` has original Wan input channel width and *must* be explicitly skipped for SCAIL-2's wider multi-condition input projection (`engine_v2.py`).
3. **Global `decord` Torch Bridge Corruption:**
   WAN's video reader switches `decord.bridge.set_bridge('torch')` globally. Running SAM in the same Python process immediately crashes when SAM calls `.asnumpy()` on a PyTorch tensor. RecastKit scopes the native `decord` bridge strictly around SAM calls (`masks.py`) and restores prior bridge state cleanly.

---

## Lesson 5: Extra Final SAM Compositing Clips Flyaway Hair

Same-frame raw vs. final-composite A/B inspection showed that re-applying a binary/feathered SAM silhouette composite at export clipped fine flyaway hair and left a subtle cutout edge. Disabling extra export compositing (`composite: false`) lets SCAIL-2's in-context whole-frame output retain organic hair fringes — while `finish_v2.py` provides a strict **linear-light compositor with an exposed-actor guard** whenever exact pixel-locked background preservation with a clean plate is required.
