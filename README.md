# INDIC-MT: Canonical vs. Non-Canonical Tokenization Research Framework

Reproducible research engineering and experimentation framework for evaluating **Canonical BPE** vs. **BPE-Dropout ($p = 0.1$)** in **English-to-Indic Neural Machine Translation** (Hindi, Tamil, Bengali), aligned with `Canonical_vs_Non_Canonical_Tokenization_Indic_MT_Report_G72.pdf`.

## Experimental Matrix

- **Languages**: Hindi (`hi`), Tamil (`ta`), Bengali (`bn`)
- **Vocabulary Sizes**: `8,000` and `16,000` (shared source–target BPE)
- **Training Data**: AI4Bharat Samanantar (`100,000` pairs/language for full; `20,000` for pilot, `seed=42`, Unicode NFC, length-filtered, deduplicated). Subsets are sampled from the first `150,000` streamed rows per language (pinned locally by SHA-256 checksums in `artifacts/manifests/data_acquisition_summary.json`), not uniformly from all ~49.7M Samanantar rows.
- **Validation / Test**: FLORES-200 `dev` (997 sentences) for validation/early stopping; `devtest` (1,012 sentences) for final evaluation only
- **Conditions**:
  - **A**: Canonical training, Canonical inference
  - **B**: BPE-dropout ($p=0.1$) training, Canonical inference
  - **C**: Canonical training, Perturbed ($p=0.1$) inference
  - **D**: BPE-dropout ($p=0.1$) training, Perturbed ($p=0.1$) inference

Checkpoint reuse: **A & C** share the canonical-trained checkpoint; **B & D** share the BPE-dropout-trained checkpoint (12 training runs → 24 evaluation runs).

## Provenance, Integrity & Quarantine Disclosures

- **Cryptographic Checkpoint–Tokenizer Binding**: Checkpoints are cryptographically bound to `SubwordTokenizer.fingerprint` (SHA-256 over vocabulary, merges, and tokenizer metadata). Training resume and evaluation enforce fingerprint matching to prevent silent vocabulary–embedding mismatches.
- **Quarantined Pre-M1.2 Artifact**: The legacy `artifacts/checkpoints/pilot_qual_hi_v8000` checkpoint was trained pre-M1.2 and is **quarantined**; it is incompatible with post-M1.2 UTF-8 byte-fallback tokenizers (`byte_fallback=True`, `prepend_scheme="never"`).
- **Scheduler CLI (`scripts/run_scheduler.py`)**: Supports `--config`, `--execute` (required to launch runs; otherwise dry-run), `--eval-only`, `--order {train-first,eval-first}`, `--allow-cpu`, `--languages` (e.g., `hi ta bn`), and `--vocab-sizes` (e.g., `8000 16000`).

## Quick Start

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Generate experiment manifest (12 train / 24 eval)
python scripts/generate_manifest.py --config configs/pilot.yaml

# 3. Acquire FLORES-200 & Samanantar (pilot/full)
python scripts/acquire_data.py --config configs/pilot.yaml

# 4. Run scheduler (dry-run by default; pass --execute to run)
python scripts/run_scheduler.py --config configs/pilot.yaml --order train-first --languages hi ta bn --vocab-sizes 8000 16000 --execute

# 5. Run tests
pytest
```

See [docs/student_guide.md](docs/student_guide.md) for the complete student workflow.
