## Summary

- What does this PR change and why?

## Verification

- [ ] `ruff check src scripts tests hf_space` passes with 0 errors
- [ ] `pytest -q` passes locally on CPU
- [ ] GPU-only imports (`torch`, `cv2`, `diffusers`, `huggingface_hub`) remain lazy
- [ ] No copyrighted footage, credentials, or model weights committed
