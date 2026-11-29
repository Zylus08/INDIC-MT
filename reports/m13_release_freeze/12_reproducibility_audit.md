# Reproducibility & Hygiene Audit Report (M1.3)

**Auditor:** Agent 10 / Lead Release Orchestrator  
**Date:** 2026-11-29

- **Git Hygiene:** Branch `audit/m13-final-release-integrity` branched cleanly from `b0ba383c05ff4e275a45a0cf2ab7ac4036b227b9`. `.gitignore` excludes `data/`, `artifacts/checkpoints/`, `artifacts/tokenizers/*`, `artifacts/predictions/`, `artifacts/metrics/`, `.venv/`, `.venv-cuda/`, `.cache/`, and `.env*`. Zero credentials or large binaries tracked.
- **Environment Separation:** `.venv` (CPU) preserved; `.venv-cuda` (`torch==2.5.1+cu121`, `sacrebleu==2.6.0`, `datasets==4.0.0`, `tokenizers==0.22.2`, `numpy==1.26.4`, `pandas==2.2.3`, `pyarrow==19.0.1`) scripted in `scripts/install_cuda.ps1` with `E:\INDIC-MT\.cache\` isolation.
- **Disk Space:** `C:` freed (`~10 GB` available); `E:` has `>90 GB` available.
- **Documentation Alignment:** `README.md` and `docs/student_guide.md` updated to match `scripts/run_scheduler.py` CLI flags, Samanantar 150k prefix-stream sampling, and `SubwordTokenizer.fingerprint` checkpoint binding.
- **Cross-Platform Portability:** Pure Python/PyTorch/HuggingFace stack; Linux GPU environments can install via `pyproject.toml` / `requirements.txt` and run identical `scripts/run_scheduler.py` commands.
