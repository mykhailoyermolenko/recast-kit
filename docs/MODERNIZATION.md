# RecastKit v2 / Studio Runbook (Colab A100 & Self-Hosted GPU)

RecastKit separates **local CPU preparation, QA, and release** from **remote GPU rendering**.
This runbook covers the v2 modernization workflow (`recast modernize`), seekable window recovery, modular finishing adapters, and SHA-256 human release gates.

---

## 1. Prepare a Character Profile & Manifest Locally (CPU)

Create a character profile modeled on [`examples/demo-character.json`](../examples/demo-character.json) and inventory your source clips:

```bash
recast inventory --source ./clips --character examples/demo-character.json --manifest manifest.json
```

Upgrade to a v2 manifest with adaptive windows (prevents tail double-exposure) and conditioning cache:

```bash
recast modernize manifest \
  --from manifest.json \
  --profile fast-relight \
  --alternate hero-relight \
  --finish flow \
  --adaptive-windows \
  --cache-conditioning \
  --output run-v2.json
```

### Built-In Render Profiles

| Profile | Adapter Stack | Steps / CFG / Shift | Notes |
| :--- | :--- | :--- | :--- |
| `fast` | `['t2v']` | `8 / 1.0 / 1.0` | Fastest baseline (skips mismatched `patch_embedding.diff`) |
| `fast-relight` | `['t2v', 'relight']` | `8 / 1.0 / 1.0` | Adds official SCAIL-2 relighting LoRA |
| `control16` | `['i2v']` | `8 / 1.0 / 1.0` | Complete `I2V` fusion (`488` LoRA pairs + `285` unpaired `.diff`) |
| `native30` / `fast-native30` | `['i2v']` / `['t2v']` | `8 / 1.0 / 1.0` | Native 30 fps rendering (skips frame interpolation) |
| `hero` / `hero-relight` | `[]` / `['relight']` | `40 / 4.0 / 5.0` | Undistilled BF16 UniPC quality ceiling (~10× compute cost) |

For multi-person or occluded clips, set `subject_seed` (first-frame binary PNG) or a full binary `subject_mask` per job under `refs/`. Optional `face_blur_model` (YuNet ONNX) confines source-face blur to the tracked subject to test source-identity leakage.

---

## 2. Run & Recover on Colab Pro (80 GB A100) or Self-Hosted CUDA

Use an isolated Python 3.12 virtualenv on Colab (`/content/recast-venv`). Export `HF_TOKEN` (never committed or persisted) for gated `facebook/sam3` weights, or pass `--skip-sam3` when supplying explicit subject masks.

```bash
export HF_TOKEN="your_huggingface_token"
PY=/content/recast-venv/bin/python
DURABLE=/content/drive/MyDrive/recast-v2

"$PY" -m recast_kit.cli setup --cache "$DURABLE/models" --skip-dependency-install
"$PY" -m recast_kit.cli modernize adapters \
  --paths reports/model-paths.json \
  --cache "$DURABLE/adapters" \
  --name t2v --name relight --name dpo

bash scripts/run-modernized-colab.sh \
  --manifest run-v2.json --source inputs --refs refs \
  --paths reports/model-paths.json \
  --checkpoint "$DURABLE/checkpoints" \
  --output /content/recast-release --label pilot-run
```

### Crash Recovery & Budget Guard

- **Window-level durability**: Every completed window stores lossless RGB, the exact decoded tail, and chained SHA-256 hashes. If Colab disconnects mid-clip, re-run the exact same command to resume from the next unrendered window.
- **Bounded smoke runs**: Add `--max-windows 1 --phase render` for a single-window GPU sanity check.
- **Unattended budget cap**: Pass `--cu-balance`, `--cu-rate`, and `--session-started` to pause cleanly before exhausting Colab compute units.
- **CUDA restart wrapper**: `scripts/run-modernized-colab.sh` automatically relaunches once on exit code `75` (fatal CUDA context fault) while preserving all committed windows.

---

## 3. Modular Neural Finishing Adapters (Optional)

All external finishing models launch **only after the diffusion engine releases VRAM** via explicit argv lists (no shell expansion):

| Stage | Profile Keys | Adapter Command (`scripts/modernization_models.py`) |
| :--- | :--- | :--- |
| **GIMM-VFI** | `interpolation: "gimm"`, `gimm_command` | `gimm --repo ... --config ... --weights ... --input {input} --output {output} --input-fps {input_fps} --output-fps {output_fps} --frames {frames}` |
| **MatAnyone 2** | `mode: "matte"`, `matte_command` | `matanyone ...` (set `matte_seed` under `refs/`) |
| **RelayVSR X2** | `vsr_command` | `relay ...` |
| **SAM 3.1** | External `subject_mask` | `sam31 ...` |

When compositing in linear light (`finish_v2.py`), RecastKit refuses to emit frames with exposed original-actor pixels unless a verified `clean_plate` or reviewed patch is supplied.

---

## 4. Technical QC, Realism Ruler & Hash-Bound Release

`complete` means technical contract verification (exact duration, display size, full decode, AAC audio offset) — **never** visual approval.

```bash
# Score AI tells on the candidate locally (CPU)
recast tells /tmp/candidate.mp4

# Record a SHA-256-bound human review decision
recast modernize review \
  --candidate /tmp/candidate.mp4 \
  --decision accept \
  --notes "Reviewed full playback, seams, and audio sync" \
  --output /tmp/review.json

# Publish verified master + duplicate aliases (refuses to overwrite mismatched masters)
recast modernize release \
  --manifest run-v2.json --job <job_id> --source ./clips \
  --candidate /tmp/candidate.mp4 --review /tmp/review.json \
  --report run-report.json --output ./final
```
