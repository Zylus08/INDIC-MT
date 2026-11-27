# Independent Scientific Audit Report — INDIC-MT

**Audit Target:** `e:\INDIC-MT` (`src/`, `configs/`, `scripts/`)  
**Reference Specification:** `C:\Users\mishr\Downloads\Canonical_vs_Non_Canonical_Tokenization_Indic_MT_Report_G72.pdf` (Group G72 Project Evaluation Report)  
**Auditor Role:** Agent 11 — Independent Scientific Auditor  

---

## Executive Summary & Readiness Classification

**Readiness Classification:** **CONDITIONALLY READY FOR EXECUTION (1 Blocking Interface Bug; Zero Fabricated Results)**

The codebase faithfully implements the controlled 2×2 experimental design, preprocessing safeguards, shared tokenizer architecture, matched Transformer and optimization budgets, strict validation/test separation, and metric/statistical definitions specified in the G72 reference report. No training, evaluation, or fabricated result artifacts exist in `artifacts/`.

Execution of the end-to-end pipeline (`scripts/run_experiment.py` / `scripts/run_scheduler.py`) is currently blocked by **one interface mismatch** between `src/data/acquire.py` and `src/data/dataset.py` regarding FLORES-200 JSONL filenames (`{split}_{lang}.jsonl` vs `{lang}_{split}.jsonl`). Once resolved, the repository is ready for pilot (`20,000` pairs) and full (`100,000` pairs) execution.

---

## 1. Criterion-by-Criterion Verification Against Reference PDF

### 1.1 Controlled Independent Variables
- **PDF Specification (Sections 3.1, 3.8, 4.2):**
  - Target languages: English → Hindi (`hi`), Tamil (`ta`), Bengali (`bn`).
  - Vocabulary sizes: `8,000` and `16,000`.
  - Training tokenization: `canonical` vs `bpe_dropout` (`p = 0.1`).
  - Test tokenization: `canonical` vs `perturbed` (`p = 0.1`).
  - 4 experimental conditions (`A`–`D`), yielding 12 training runs and 24 evaluation runs (reusing `model_A` for `A`/`C` and `model_B` for `B`/`D`).
- **Code Verification:**
  - `src/utils/config.py`: `LANGUAGE_METADATA` defines `hi` (`hin_Deva`), `ta` (`tam_Taml`), and `bn` (`ben_Beng`). `CONDITION_MATRIX` defines:
    - `A`: `("canonical", "canonical")`
    - `B`: `("bpe_dropout", "canonical")`
    - `C`: `("canonical", "perturbed")`
    - `D`: `("bpe_dropout", "perturbed")`
  - `configs/full.yaml` & `configs/pilot.yaml`: `languages: ["hi", "ta", "bn"]`, `vocab_sizes: [8000, 16000]`, `dropout_p: 0.1`.
  - `src/utils/manifest.py`: `generate_experiment_manifest` generates exactly 12 `TrainingRunSpec` entries and 24 `EvaluationRunSpec` entries, mapping `A`/`C` to the `canonical` `best.pt` and `B`/`D` to the `bpe_dropout` `best.pt`.
- **Status:** **ALIGNED**

### 1.2 Shared Training Data & Preprocessing
- **PDF Specification (Sections 3.2, 3.3, 3.9, 4.2):**
  - Training corpus: AI4Bharat Samanantar (`100,000` pairs/language, `seed=42`).
  - Preprocessing: Unicode `NFC` normalization on source and target, exact deduplication after normalization, length filtering, contamination check, and deterministic sampling.
- **Code Verification:**
  - `src/data/preprocess.py`:
    - `normalize_text` applies `unicodedata.normalize("NFC", text)` and collapses whitespace.
    - `preprocess_samanantar` normalizes `src` and `tgt`, deduplicates exact `(src, tgt)` pairs (`cfg.deduplicate=True`), filters via `passes_length_filter` (`min_chars=3`, `max_chars=512`, `min_words=1`, `max_words=100`, `max_length_ratio=3.0`), removes any pair whose normalized `src` or `tgt` matches FLORES-200 `dev` or `devtest` (`contamination_removed`), and samples `cfg.sample_size` (`100,000` in `configs/full.yaml`, `20,000` in `configs/pilot.yaml`) using `random.Random(cfg.seed)` (`seed=42`).
  - `scripts/prepare_data.py` passes both `dev_{lang}.jsonl` and `devtest_{lang}.jsonl` to `preprocess_samanantar` for decontamination.
- **Status:** **ALIGNED**

### 1.3 Shared Tokenizer Definitions
- **PDF Specification (Sections 3.4, 3.5, 4.2):**
  - Identical vocabulary and merge table across canonical and BPE-dropout (`p = 0.1`) conditions.
  - Exact NFC round-trip preservation after perturbation (`assert detokenize(x_alt) == NFC(x)`).
  - PDF notes *"SentencePiece/BPE configuration: [insert exact model type and settings]"*.
- **Code Verification:**
  - `src/tokenization/bpe_tokenizer.py`: `train_bpe_tokenizer` trains a shared source+target BPE model (`shared_vocab=True`) on `[src] + [tgt]` from `train.jsonl` using HuggingFace `tokenizers` (`models.BPE`, `normalizers.NFC()`, `pre_tokenizers.Metaspace()`, `decoders.Metaspace()`, `min_frequency=2`, `special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"]`).
  - `SubwordTokenizer` loads the exact same `vocab.json` and `merges.txt` for both `dropout_p=0.0` (canonical) and `dropout_p=0.1` (BPE-dropout / seeded `_bpe_encode_word`).
  - `src/tokenization/perturbation.py` (`generate_perturbed_corpus`) and `src/evaluation/evaluate.py` (`_verify_nfc_roundtrip`, `strict_nfc_roundtrip=True`) enforce exact NFC round-trip decoding.
- **Deviation / Documentation Note:** The PDF mentions SentencePiece in prose (Sections 2.4, 3.4, 4.2), whereas the implementation uses HuggingFace `tokenizers` BPE with `Metaspace` pre-tokenization/decoding (functionally equivalent to SentencePiece BPE with `▁` metaspace). The final report must explicitly document HuggingFace `tokenizers` BPE + `Metaspace` in Table 4.2.
- **Status:** **ALIGNED (with tooling specification note)**

### 1.4 Comparable Model Architectures
- **PDF Specification (Sections 3.6, 3.9, 4.2):**
  - Identical Transformer encoder-decoder architecture across all conditions.
- **Code Verification:**
  - `configs/full.yaml`, `configs/pilot.yaml`, and `src/utils/config.py` (`ModelConfig`):
    - `num_encoder_layers: 3`, `num_decoder_layers: 3`
    - `d_model: 256`, `nhead: 4`, `dim_feedforward: 1024`
    - `dropout: 0.1`, `max_seq_len: 128`
    - `tie_embeddings: true`, `tie_output_projection: true`
  - `src/models/transformer.py` (`Seq2SeqTransformer`) and `scripts/run_experiment.py` initialize `model_A` and `model_B` with identical `ModelConfig` and `set_seed(run_spec["seed"])`.
- **Status:** **ALIGNED**

### 1.5 Matched Optimization Budgets
- **PDF Specification (Sections 3.1, 3.8, 4.2):**
  - Identical training steps, batching, optimizer, learning rate, and warmup schedule across `A`/`C` and `B`/`D`.
- **Code Verification:**
  - `configs/full.yaml`: `max_steps: 20000`, `batch_tokens: 4096`, `max_batch_sentences: 64`, `grad_accum_steps: 2`, `lr: 0.0005`, `warmup_steps: 1000`, `weight_decay: 0.01`, `betas: [0.9, 0.98]`, `label_smoothing: 0.1`, `grad_clip: 1.0`, `mixed_precision: fp16`.
  - `configs/pilot.yaml`: `max_steps: 2000`, `batch_tokens: 2048`, `warmup_steps: 200` (matched across `A`/`C` and `B`/`D` within the pilot).
  - `src/training/trainer.py`: `Trainer` uses `AdamW`, `WarmupInverseSqrtScheduler` (default), `DynamicTokenBatcher`, and provides `verify_matched_optimization_budget` to programmatically assert budget equality.
  - `scripts/run_experiment.py`: `on_epoch_start` re-encodes training pairs with BPE-dropout (`seed + epoch * 1_000_003`) each epoch for `bpe_dropout`, while keeping step budget and batching identical.
- **Status:** **ALIGNED**

### 1.6 Validation / Test Separation
- **PDF Specification (Sections 3.2, 3.3, 3.12, 4.2):**
  - FLORES-200 `dev` (997 sentences) strictly for validation and checkpoint selection; FLORES-200 `devtest` (1,012 sentences) strictly held out for final evaluation.
- **Code Verification:**
  - `src/data/acquire.py`: `FLORES_EXPECTED_COUNTS = {"dev": 997, "devtest": 1012}` with `verify_flores_integrity`.
  - `scripts/run_experiment.py`: `run_training` loads `"dev"` for validation and `best.pt` selection (`val_loss < self.best_val_loss`); `run_evaluation` loads `"devtest"` using `best.pt`.
- **Status:** **ALIGNED (subject to blocking filename bug in Section 2.1)**

### 1.7 Reproducibility & Metric Definitions
- **PDF Specification (Sections 3.7, 3.10, 4.2, 4.4):**
  - SacreBLEU BLEU, chrF++ (`word_order=2`), fertility (`total_subwords / total_whitespace_words`), fixed beam search, and exact comparison formulas:
    - `Δ_train = B - A`
    - `Robustness_loss_A = A - C`
    - `Robustness_loss_B = B - D`
    - `Robustness_gain = (A - C) - (B - D)`
- **Code Verification:**
  - `src/evaluation/metrics.py`: `compute_corpus_bleu` (`sacrebleu.metrics.BLEU()`), `compute_corpus_chrfpp` (`sacrebleu.metrics.CHRF(word_order=2)`), `compute_text_fertility` (`total_tokens / total_words`).
  - `src/evaluation/evaluate.py`: Fixed beam search (`beam_width=4`, `length_penalty=0.6`, `max_decode_len=128`), deterministic per-sentence perturbation (`perturbation_seed + idx`), logs SacreBLEU signatures and `src_fertility`.
  - `src/analysis/stats.py`: `compute_condition_comparisons` implements the exact 4 comparison formulas above.
- **Status:** **ALIGNED**

### 1.8 Mandatory Scientific Safeguards
- **No Fabricated Results:** Confirmed. `artifacts/checkpoints`, `artifacts/predictions`, and `artifacts/metrics` contain no run outputs; `src/analysis/tables.py` marks all missing/unexecuted entries as `PENDING`.
- **Source-Side English Perturbation vs. Target-Side Indic Morphology:**
  - During **training** (`B`, `D`), `scripts/run_experiment.py` (`_encode_pairs`) applies BPE-dropout to **both** English source and Indic target sequences.
  - During **evaluation** (`C`, `D`), `src/evaluation/evaluate.py` (`_encode_source`) perturbs **only the English source** input, while the Indic target is generated autoregressively by beam search. Therefore, `A - C` and `B - D` measure sensitivity/robustness to **English source-side** segmentation variation, whereas target-side Indic morphological effects are only tested indirectly via training-time target regularization (`B - A`).
- **Single `p = 0.1` Limitation:** Both `configs/full.yaml` and `configs/pilot.yaml` fix `dropout_p: 0.1`. As noted in PDF Section 3.11 (H3) and 4.7, no conclusions about the full dropout-probability curve can be drawn without additional `p` sweeps.
- **Bootstrap CI vs. Multi-Seed Variance:** `src/analysis/stats.py` (`paired_bootstrap_ci`) explicitly warns in its docstring and returned `metadata` that sentence-level paired bootstrap CIs measure **test-set sampling uncertainty** for fixed checkpoints and are **not** a substitute for multi-seed training variance. Currently, `configs/full.yaml` and `configs/pilot.yaml` configure only a single training seed (`seed: 42`).

---

## 2. Identified Deviations, Bugs, and Gaps

### 2.1 Blocking Bug: FLORES-200 JSONL Filename Mismatch
- **Location:** `src/data/acquire.py` (line 429) vs. `src/data/dataset.py` (lines 96–100).
- **Details:** `acquire_flores200` writes extracted FLORES-200 splits as `{split}_{lang}.jsonl` (e.g., `data/raw/flores200/dev_hi.jsonl`, `devtest_hi.jsonl`), which `scripts/prepare_data.py` correctly reads. However, `load_flores_split` in `src/data/dataset.py` checks only:
  - `base_dir / lang / f"{split}.jsonl"`
  - `base_dir / f"{lang}_{split}.jsonl"` (e.g., `hi_dev.jsonl`)
  - `base_dir / f"{split}.jsonl"`
- **Impact:** Calling `scripts/run_experiment.py` for training or evaluation will raise `FileNotFoundError` when loading FLORES-200 `dev` or `devtest`.

### 2.2 Non-Blocking Engineering Observation: Beam Search Fallback in `evaluate.py`
- **Location:** `src/evaluation/evaluate.py` (lines 166–168, 189–201) vs. `src/models/transformer.py` (line 178).
- **Details:** `_beam_search_decode` checks `callable(getattr(model, "decode", None))`, whereas `Seq2SeqTransformer` defines `decode_step(...)`. As a result, `has_enc_dec` evaluates to `False` and `_beam_search_decode` falls back to `model(src_expanded, tgt_tensor)`, re-encoding the source sequence at every decoding step instead of reusing cached encoder `memory`.
- **Impact:** Output correctness is unaffected (single unpadded source sequence per call), but inference throughput is slower than using cached encoder memory (or `src/models/decoding.py:beam_search_decode`).

### 2.3 Methodological Reporting Gap: Fertility Scope (Table 4.3.2)
- **Details:** `src/evaluation/evaluate.py` logs `src_fertility` on the **FLORES-200 devtest English source** sentences. PDF Table 4.3.2 requires specifying whether fertility is measured on the training corpus, FLORES input, or both (and keeping them separate). Target-side Indic fertility (canonical vs. BPE-dropout on Samanantar `train.jsonl` or FLORES references) is not automatically exported by `evaluate.py`, though `src/tokenization/perturbation.py:compute_fertility` supports computing it.

---

## 3. Summary Checklist

| Audit Dimension | Alignment | Blocking Issues |
|---|---|---|
| 1. Independent Variables (`hi`/`ta`/`bn`, `8k`/`16k`, `A`–`D`) | Verified | None |
| 2. Data & Preprocessing (NFC, dedup, length filter, `seed=42`, decontamination) | Verified | None |
| 3. Shared Tokenizer (`vocab.json`/`merges.txt`, NFC round-trip) | Verified (HF BPE+Metaspace note) | None |
| 4. Model Architecture (`3L/3L`, `d=256`, `h=4`, `ff=1024`, `drop=0.1`, `len=128`) | Verified | None |
| 5. Matched Optimization Budgets (`A`/`C` & `B`/`D`) | Verified | None |
| 6. Validation/Test Separation (`dev` vs `devtest`) | Verified in logic | **1 (`acquire.py` vs `dataset.py` filename mismatch)** |
| 7. Reproducibility & Metrics (SacreBLEU, chrF++ `wo=2`, fertility) | Verified | None (document `src_fertility` scope) |
| 8. Scientific Safeguards (no fabricated scores, `p=0.1`, CI vs seed variance) | Verified | None |
