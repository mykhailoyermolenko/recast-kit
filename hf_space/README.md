---
title: RecastKit — AI Video Tells Checker
emoji: 🎬
colorFrom: purple
colorTo: green
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
license: mit
short_description: Drop any AI video to see its AI Tells & Real-Phone Band score in 5 seconds (CPU)
---

# RecastKit — AI Video Tells Checker

Drop any AI-generated video (**Kling, Veo, Sora, Wan, Runway, SCAIL-2**) to inspect:
- **Native 8×8 Noise Floor** vs. the genuine smartphone capture band (`0.00–0.76`)
- **Skin Texture**, **Hair Boil**, **Gradient Banding**, and **High-Frequency Energy**
- **A/B Filter Check**: verify whether a realism filter, denoiser, or interpolator actually helped — or silently destroyed 30% of facial detail.

Powered by **[RecastKit on GitHub](https://github.com/mykhailoyermolenko/recast-kit)** (MIT License).

## Run Locally or Deploy to Your Own Free Hugging Face Space

```bash
# Run locally on CPU
pip install -e ".[space]"
python3 hf_space/app.py

# Or deploy live to a free CPU Hugging Face Space in one command
HF_TOKEN=hf_your_write_token python3 scripts/deploy_hf_space.py
```
