# Independent Scientific Audit Report — INDIC-MT (M1.2)

**Audit Target:** `E:\INDIC-MT` (`src/`, `configs/`, `scripts/`, `artifacts/`, `docs/`)  
**Reference Specification:** `C:\Users\mishr\Downloads\Canonical_vs_Non_Canonical_Tokenization_Indic_MT_Report_G72.pdf` (Group G72 Project Evaluation Report)  
**Auditor Role:** Agent 7 — Independent Scientific Auditor (CPU-only audit; no GPU jobs executed)  

---

## Executive Summary & Readiness Classification

**M1.2 Audit Verdict:** **READY FOR EXECUTION (0 Blocking Issues; Zero Fabricated Results)**

All M1.1 blocking and performance issues have been resolved, and all 83 CPU unit tests (`pytest -q`) pass. Specifically:
1. **FLORES-200 Filename Bug Resolved:** `src/data/dataset.py` (`load_flores_split`) now checks `base_dir / f"{split}_{lang}.jsonl"` first, matching `src/data/acquire.py` and `data/raw/flores200/`.
2. **0% `<unk>` & Exact NFC Round-Trip Achieved:** `src/tokenization/bpe_tokenizer.py` now enables UTF-8 byte fallback (`<0x00>..0xFF`) and `Metaspace(prepend_scheme="never")` across both `train_bpe_tokenizer` and `SubwordTokenizer` (including `_encode_pieces_seeded`). Independent CPU verification across all **12 retrained tokenizers** (`pilot`/`full` × `hi`/`ta`/`bn` × `v8000`/`v16000`) confirms **0 `<unk>` tokens** and **0 NFC round-trip mismatches** on FLORES-200 `dev` (997 pairs/lang) and `devtest` (1,012 pairs/lang) under both canonical (`dropout_p=0.0`) and perturbed (`dropout_p=0.1`, `seed=42`) encoding.
3. **Cached-Encoder Batched Beam Search:** `src/models/decoding.py` (`beam_search_decode`) and `src/evaluation/evaluate.py` (`evaluate_condition`) now use `@torch.inference_mode()`, single-pass `model.encode()` with cached `memory` across `model.decode_step()`, length-sorted batching, and `strict_nfc_roundtrip=True` preservation.
4. **Pilot/Full Isolation & Checkpoint Reuse:** `src/utils/manifest.py` and `scripts/run_scheduler.py` enforce strict `pilot` vs `full` artifact isolation, reuse `canonical/best.pt` for `A`/`C` and `bpe_dropout/best.pt` for `B`/`D`, and match optimization budgets across paired conditions.
5. **Zero Fabricated Results:** `artifacts/metrics/` and `artifacts/predictions/` contain no experimental outputs (`.gitkeep` only); `artifacts/checkpoints/` contains only the 200-step GPU qualification smoke checkpoint (`pilot_qual_hi_v8000`).

---

## 1. Criterion-by-Criterion M1.2 Verification

### 1.1 Controlled Independent Variables & Checkpoint Reuse
- **Code & Manifests Verified:**
  - `src/utils/config.py`: `LANGUAGE_METADATA` defines `hi` (`hin_Deva`), `ta` (`tam_Taml`), and `bn` (`ben_Beng`). `CONDITION_MATRIX` defines `A: ("canonical", "canonical")`, `B: ("bpe_dropout", "canonical")`, `C: ("canonical", "perturbed")`, `D: ("bpe_dropout", "perturbed")`.
  - `configs/pilot.yaml` & `configs/full.yaml`: `languages: ["hi", "ta", "bn"]`, `vocab_sizes: [8000, 16000]`, `dropout_p: 0.1`, `perturbation_seed: 42`.
  - `src/utils/manifest.py`: `generate_experiment_manifest` produces 12 `TrainingRunSpec` entries and 24 `EvaluationRunSpec` entries, mapping `A`/`C` to the `canonical` `best.pt` and `B`/`D` to the `bpe_dropout` `best.pt`.
- **Status:** **ALIGNED**

### 1.2 Shared Training Data, Preprocessing & Provenance
- **Code & Artifacts Verified:**
  - `artifacts/manifests/data_acquisition_summary.json` documents authentic `ai4bharat/samanantar` (`150,000` raw rows/lang, `revision: 0.0.0`, SHA-256 checksums) and `facebook/flores200` (`dev`: `997`/lang, `devtest`: `1,012`/lang, SHA-256 checksums).
  - Processed `train.jsonl` splits (`pilot`: `20,000`/lang; `full`: `100,000`/lang) record `seed: 42`, `normalization: "NFC"`, `sample_after_filter: true`, and `contamination_removed` (`0` for `hi`/`ta`, `1` for `bn`).
  - `docs/real_data_audit.md` confirms `0` non-NFC strings, `0` exact pair duplicates, and `0` remaining FLORES-200 overlap across all processed `train.jsonl` files.
- **Status:** **ALIGNED**

### 1.3 Tokenization Integrity (Byte Fallback, Metaspace, Seeded BPE-Dropout)
- **Code Verified:**
  - `src/tokenization/bpe_tokenizer.py`:
    - Defines `_BYTE_TOKENS = [f"<0x{b:02X}>" for b in range(256)]` and reserves 256 slots (`trainer_vocab_size = max(vocab_size - 256, len(special_tokens))`) so `actual_vocab_size <= requested_vocab_size` (`8,000` or `16,000`).
    - Configures `normalizers.NFC()`, `pre_tokenizers.Metaspace(prepend_scheme="never")`, and `decoders.Sequence([decoders.ByteFallback(), decoders.Metaspace(prepend_scheme="never")])`.
    - `SubwordTokenizer._encode_pieces_seeded` normalizes input to NFC, pre-tokenizes with `Metaspace(prepend_scheme="never")`, and runs `_bpe_encode_word(..., dropout_p=dropout_p, rng=random.Random(seed), vocab=self.vocab, byte_fallback=self.byte_fallback)`.
  - `src/tokenization/perturbation.py`: `generate_perturbed_corpus` derives deterministic per-sentence seeds from `random.Random(seed)` (`seed=42`) and asserts `decoded == expected_nfc`.
- **Live CPU Verification (All 12 Tokenizers in `artifacts/tokenizers/`):**
  - Verified all 12 `meta.json` / `vocab.json` / `merges.txt` / `tokenizer.json` bundles contain all 256 `<0x00>..0xFF` byte tokens, `prepend_scheme="never"`, and `vocab_size <= target`.
  - Verified **0 `<unk>` tokens** and **0 NFC round-trip mismatches** on all FLORES-200 `dev` and `devtest` splits (`hi`, `ta`, `bn`) for both canonical (`dropout_p=0.0`) and perturbed (`dropout_p=0.1`, `seed=42`) encoding.
- **Status:** **ALIGNED**

### 1.4 Comparable Model Architectures & Matched Optimization Budgets
- **Code & Configs Verified:**
  - Identical `ModelConfig` (`3L/3L`, `d_model=256`, `nhead=4`, `dim_feedforward=1024`, `dropout=0.1`, `max_seq_len=128`, `tie_embeddings=true`, `tie_output_projection=true`).
  - `configs/full.yaml` (`max_steps=20000`, `batch_tokens=4096`, `grad_accum_steps=2`, `lr=0.0005`, `warmup_steps=1000`) and `configs/pilot.yaml` (`max_steps=2000`, `batch_tokens=2048`, `grad_accum_steps=2`, `lr=0.0005`, `warmup_steps=200`) are matched across `A`/`C` and `B`/`D`.
  - `scripts/run_experiment.py` applies `dropout_p=0.0` for `canonical` and `dropout_p=0.1` (re-encoded per epoch with `seed + epoch * 1_000_003`) for `bpe_dropout`, keeping step budgets and batching identical.
- **Status:** **ALIGNED**

### 1.5 Decoding & Evaluation Pipeline
- **Code Verified:**
  - `src/models/decoding.py`: `beam_search_decode` is decorated with `@torch.inference_mode()`, calls `model.encode(src, src_key_padding_mask=src_key_padding_mask)` once per batch, and runs `model.decode_step(...)` autoregressively with cached `memory_exp` and `mask_exp`.
  - `src/evaluation/evaluate.py`: `evaluate_condition` verifies `_supports_fast_beam_search(model)`, sorts sequences by length to minimize padding waste (restoring original order), runs inside `with torch.inference_mode(), autocast_ctx:`, enforces `strict_nfc_roundtrip=True`, and uses `perturbation_seed + idx` (`perturbation_seed=42`) for fixed deterministic perturbations across matched evaluations (`C` vs `D`).
- **Status:** **ALIGNED**

### 1.6 Validation / Test Separation & Scheduler Isolation
- **Code Verified:**
  - `scripts/run_experiment.py`: `run_training` loads FLORES `"dev"` for validation/`best.pt` selection; `run_evaluation` loads FLORES `"devtest"` for final evaluation.
  - `scripts/run_scheduler.py`: `validate_experiment_isolation` enforces strict `pilot` vs `full` separation across `run_id`, `eval_id`, `train_run_id`, `checkpoint_dir`, `checkpoint_path`, `tokenizer_dir`, `data_dir`, `prediction_path`, and `metrics_path`. `is_training_complete` checks `last.pt`, `best.pt`, and `train_log.jsonl` (`last_step >= max_steps`); `is_eval_complete` checks both `prediction_path` and `metrics_path` (`bleu` and `chrfpp` non-None). Dry-run scheduler checks on both `configs/pilot.yaml` (`0/12` train, `0/24` eval) and `configs/full.yaml` (`0/12` train, `0/24` eval) succeeded.
- **Status:** **ALIGNED**

### 1.7 Statistical Comparisons & Scientific Safeguards
- **Code Verified:**
  - `src/analysis/stats.py` (`compute_condition_comparisons`) implements the exact four comparisons:
    - `training_effect = B - A`
    - `canonical_robustness_loss = A - C`
    - `stochastic_robustness_loss = B - D`
    - `robustness_gain = (A - C) - (B - D)`
  - `paired_bootstrap_ci` explicitly notes in its docstring and metadata that sentence-level bootstrap CIs measure test-set sampling uncertainty only and do not replace multi-seed training variance.
  - Single `p = 0.1` limitation and English source-side evaluation perturbation scope remain accurately documented.
- **Status:** **ALIGNED**

---

## 2. Non-Blocking Documentation & Engineering Notes

1. **Stale Pre-M1.2 Figures in `docs/real_data_audit.md` & `artifacts/manifests/pilot_qualification.json`:**
   - `docs/real_data_audit.md` (Section 4.1–4.3) still records pre-byte-fallback `<unk>` rates (`0.004%–0.111%`) and 4 leading-space NFC mismatches on `dev_hi.jsonl`. As verified on CPU in Section 1.3 above, the retrained M1.2 tokenizers in `artifacts/tokenizers/` now have **0 `<unk>` tokens** and **0 NFC mismatches**.
   - `artifacts/manifests/pilot_qualification.json` (`est_full_devtest_1012_sec: 5220.7`, yielding `eval ~34.80h` in `run_scheduler.py` dry-run) was measured prior to the M1.2 cached-encoder batched beam search optimization. Re-running pilot qualification on GPU will update the eval ETA.
2. **Minor Length-Penalty Definition Difference Between Fast and Fallback Beam Search:**
   - `src/models/decoding.py:beam_search_decode` computes `_length_penalty(new_len, alpha)` using total tensor length including `<bos>`, whereas the legacy fallback `src/evaluation/evaluate.py:_beam_search_decode` uses `len(seq) - 1` (excluding `<bos>`). All `Seq2SeqTransformer` evaluations route through `beam_search_decode` (`_supports_fast_beam_search(model) == True`), so all 24 experimental runs are internally consistent.
3. **Fertility Reporting Scope (PDF Table 4.3.2):**
   - `evaluate.py` logs `src_fertility` on FLORES-200 `devtest` English sources; target-side Indic fertility on `train.jsonl` or FLORES references should be reported separately via `src/tokenization/perturbation.py:compute_fertility`.

---

## 3. CPU Verification Summary

| Check | Scope | Result |
|---|---|---|
| `E:\INDIC-MT\.venv\Scripts\python.exe -m pytest -q` | Full test suite | **83 passed** (0 failed, 0 skipped) |
| Live tokenizer audit (CPU) | All 12 tokenizers × FLORES `dev` & `devtest` (`hi`, `ta`, `bn`) | **0 `<unk>`**, **0 NFC mismatches** (canonical & `p=0.1, seed=42`) |
| `scripts/run_scheduler.py` dry-run | `configs/pilot.yaml` & `configs/full.yaml` | **PASS** (`0/12` train, `0/24` eval, isolation verified) |
| `artifacts/` inspection | `checkpoints/`, `metrics/`, `predictions/` | **Zero fabricated results** (only `pilot_qual_hi_v8000` smoke checkpoint) |
