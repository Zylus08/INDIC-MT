# Experimental Limitations & Disclosures (E1.0)

1. **Prefix-Stream Sampling Frame:** `20k` (`pilot`) and `100k` (`full`) subsets were sampled (`seed=42`) from the first `150,000` streamed Samanantar rows per language rather than uniformly from all 49.7M rows.
2. **Single Dropout Probability:** Only `p = 0.1` is evaluated; results cannot be extrapolated to the full dropout probability curve.
3. **Source-Side Perturbation:** Conditions `C` and `D` perturb English source tokenization only; this does not directly measure target-side Indic morphological robustness.
4. **Single Seed Default:** `configs/full.yaml` uses `seed = 42`. Paired sentence-level bootstrap CIs (`src/analysis/stats.py`) measure test-set sampling uncertainty, not training-seed initialization variance.
5. **Local Disk & VRAM Constraints:** `C:` drive has `0.28 GB` free (keep `TEMP`, `TMP`, `UV_CACHE_DIR` pointed to `E:\INDIC-MT\.cache\`). RTX 3050 has `4 GB` VRAM (`fp16` `4096×2` is the safest default).
