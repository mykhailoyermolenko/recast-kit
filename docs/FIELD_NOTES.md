# Production Field Notes: 5 Lessons from Running 14B Video Character Replacement

Everything in RecastKit exists because something broke on real handheld video.
These notes cover what we learned running SCAIL-2 replacement on 14 handheld clips, plus a finishing sweep on one AI clip measured against two real phone clips. We highlight what **failed** so other engineers don't burn GPU hours repeating dead ends.

---

## Lesson 1: Most "AI Realism" Finishing Presets Overshot Real-Phone Noise

Before building any post-processing layer, we benchmarked 3 popular open-source finishing pipelines (**Phone Native**, **CamSim v2**, and **Camera Forensic Realism** — 12 fixed presets) on one quantitative ruler against genuine smartphone video (`benchmarks/realism/real-phone-band.json`).

**What surprised us:**
1. **The raw AI clip was already inside the real-phone texture band.**
   - Raw AI clip: `dead-flat 2.18%`, `noise floor 0.69`, `median block sd 4.13`.
   - Genuine Android phone export: `dead-flat 2.28%`, `noise floor 0.76`, `median block sd 4.33`.
2. **10 of the 12 presets pushed the noise floor above the real-phone ceiling.**
   - Those 10 landed between `0.77` and `1.27`; the Android clip set the `0.76` ceiling.
   - Two stayed in range: `pn-a-encode` at `0.65` and `pn-d-phonefile` at `0.47`, the lowest we measured.
3. **The plain 4 Mbps H.264 encode was the only preset that stayed in the phone range with face detail intact.**
   - `pn-a-encode` (all filters off): `SSIM 0.987`, `Oklab ΔE 0.79`, `face sharpness 1.00×`, `dead-flat 3.10%`, `noise floor 0.65`, `median sd 4.09`.
4. **Denoising to hit statistical targets hurts human realism.**
   - `hqdn3d 4` matched compression statistics (`dead-flat 4.69%`, `floor 0.41`), but wiped out **29% of face high-frequency energy** (`0.71×`) and melted hair strands at 1:1.

**Takeaway:** Classical finishing can make the *file container* and color grade plausible, but it cannot synthesize skin pores or hair strands that the diffusion generator never drew.

---

## Lesson 2: FFmpeg `minterpolate` Warped Fingers and Hair in Fast Motion

16 fps cadence is the loudest perceptual tell in video diffusion. In our test, interpolating 16 → 30 fps with `minterpolate` warped fingers and hair in fast motion, so a dedicated interpolator (RIFE, FILM) is a better bet if you need 30 fps.

**Takeaway:** Don't hide 16 fps behind `minterpolate`. Either render natively at 30 fps (supported via `native30` / `fast-native30` profiles) or run a dedicated neural interpolator after releasing diffusion VRAM (RecastKit ships a clean `GIMM-VFI` adapter in `scripts/modernization_models.py`).

---

## Lesson 3: More Steps (`Base40 CFG5`) & DPO Alone Didn't Fix Artifacts — Reference Geometry Did

On one close-up clip, our initial generic arms-down character reference produced a phantom extra sleeve behind a raised arm:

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
