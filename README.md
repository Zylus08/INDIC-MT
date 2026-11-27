# INDIC-MT: Canonical vs. Non-Canonical Tokenization Research Framework

Reproducible research engineering and experimentation framework for evaluating **Canonical BPE** vs. **BPE-Dropout ($p = 0.1$)** in **English-to-Indic Neural Machine Translation** (Hindi, Tamil, Bengali), aligned with `Canonical_vs_Non_Canonical_Tokenization_Indic_MT_Report_G72.pdf`.

## Experimental Matrix

- **Languages**: Hindi (`hi`), Tamil (`ta`), Bengali (`bn`)
- **Vocabulary Sizes**: `8,000` and `16,000` (shared source–target BPE)
- **Training Data**: AI4Bharat Samanantar (`100,000` pairs/language for full; `20,000` for pilot, seed `42`, Unicode NFC, length-filtered, deduplicated)
- **Validation / Test**: FLORES-200 `dev` (997 sentences) for validation/early stopping; `devtest` (1,012 sentences) for final evaluation only
- **Conditions**:
  - **A**: Canonical training, Canonical inference
  - **B**: BPE-dropout ($p=0.1$) training, Canonical inference
  - **C**: Canonical training, Perturbed ($p=0.1$) inference
  - **D**: BPE-dropout ($p=0.1$) training, Perturbed ($p=0.1$) inference

Checkpoint reuse: **A & C** share the canonical-trained checkpoint; **B & D** share the BPE-dropout-trained checkpoint (12 training runs → 24 evaluation runs).

## Quick Start

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Generate experiment manifest (12 train / 24 eval)
python scripts/generate_manifest.py --config configs/pilot.yaml

# 3. Acquire FLORES-200 & Samanantar (pilot/full)
python scripts/acquire_data.py --config configs/pilot.yaml

# 4. Run tests
pytest
```

See [docs/student_guide.md](docs/student_guide.md) for the complete student workflow.
