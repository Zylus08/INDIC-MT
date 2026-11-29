# E1.0-A Execution Preflight Report

**Classification:** `READY FOR AUTHORIZED EXECUTION`  
**Date:** 2026-11-29  
**Release Tag:** `v1.0.0-rc1` (`a23e1a02bb611c6c48b0a108897dcfa34140067a` on `audit/m13-final-release-integrity`)

## Preflight Checklist (15/15)
1. **Release tag & commit:** Verified `v1.0.0-rc1` @ `a23e1a02bb611c6c48b0a108897dcfa34140067a`.
2. **Working tree:** Clean prior to E1.0 untracked evidence creation (`reports/e10_experimental_execution/`).
3. **CUDA environment:** `.venv-cuda` activated (`torch==2.5.1+cu121`, `cuda: True`, `NVIDIA GeForce RTX 3050 Laptop GPU`).
4. **GPU tensor computation:** Verified `32×32` CUDA matmul.
5. **Disk space:** `C:` = `0.28 GB` free; `E:` = `91.59 GB` free.
6. **Cache/temp redirection:** `TEMP`, `TMP`, and `UV_CACHE_DIR` redirected to `E:\INDIC-MT\.cache\`.
7. **Authentic datasets:** Samanantar `hi`/`ta`/`bn` (`20k` pilot, `100k` full) and FLORES-200 `dev`/`devtest` SHA-256 verified.
8. **Tokenizer fingerprints:** All 12 tokenizers verified (`SubwordTokenizer.fingerprint == compute_tokenizer_fingerprint`).
9. **Quarantine exclusion:** `artifacts/checkpoints/pilot_qual_hi_v8000/QUARANTINED_PRE_M12.txt` verified present.
10. **Manifests:** `pilot` (12 train / 24 eval) and `full` (12 train / 24 eval) verified.
11. **Regression suite:** `95 passed, 0 failed in 15.91s` in `.venv-cuda`.
12. **Scheduler dry-run:** `pilot` (`0/12` train, `0/24` eval) and `full` (`0/12` train, `0/24` eval) verified.
13. **Final experiment state:** `0` assessed runs falsely marked complete; `artifacts/metrics/` and `artifacts/predictions/` empty.
