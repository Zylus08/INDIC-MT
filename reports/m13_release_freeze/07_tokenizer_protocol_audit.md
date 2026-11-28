# M13 Release Freeze — Tokenization and Experimental Protocol Forensic Audit

**Auditor:** Agent 5 (Tokenization and Experimental Protocol Auditor)  
**Scope:** Wave A Read-Only Forensic Audit (`src/` unmodified; `flores200/devtest` untouched)  
**Date:** 2026-11-28  

---

## Executive Summary

A forensic audit was conducted across [bpe_tokenizer.py](file:///E:/INDIC-MT/src/tokenization/bpe_tokenizer.py), [perturbation.py](file:///E:/INDIC-MT/src/tokenization/perturbation.py), [run_experiment.py](file:///E:/INDIC-MT/scripts/run_experiment.py), [pilot_experiment_manifest.json](file:///E:/INDIC-MT/artifacts/manifests/pilot_experiment_manifest.json), [full_experiment_manifest.json](file:///E:/INDIC-MT/artifacts/manifests/full_experiment_manifest.json), all **12** trained tokenizers (`pilot`/`full` × `hi`/`ta`/`bn` × `v8000`/`v16000`), and authentic `train_sample` + `flores_dev` corpora.

| Severity | Count | Summary |
|---|---:|---|
| **P0 (Critical)** | 0 | No tokenizer corruption, `<unk>` leakage, NFC round-trip failure, or manifest mismatch found. |
| **P1 (High)** | 2 | (1) Identical `pair_seed = seed + idx` shared by `src` and `tgt` in `_encode_pairs`; (2) `epoch=0` training seed (`42 + idx`) collides with evaluation `perturbation_seed` (`42 + idx`) and `run_training` redundantly encodes `epoch=0` twice. |
| **P2 (Medium)** | 1 | Per-epoch BPE-dropout (`_on_epoch_start`) instead of per-iteration dropout, coupled with pure-Python `O(L^2)` `_encode_pieces_seeded` latency on `full` (100k pairs/epoch). |
| **P3 (Low)** | 1 | Post-dropout truncation to `max_seq_len - 2` (`126`) in `_encode_pairs` truncates slightly more tokens under `bpe_dropout` than `canonical`. |

All **9/9** existing unit tests in `tests/test_tokenization.py` pass (`1.31s`).

---

## 1. Tokenizer Architecture & Artifact Verification (12/12 Tokenizers)

Every `(experiment, language, vocab_size)` tuple in `{pilot, full} × {hi, ta, bn} × {8000, 16000}` was inspected on disk and via `SubwordTokenizer.from_dir(...)`:

| Check | Result | Evidence |
|---|---|---|
| Shared `vocab.json` & `merges.txt` across matched conditions | **PASS** | Single `artifacts/tokenizers/{exp}/{lang}/v{vocab_size}` directory shared by `canonical` & `bpe_dropout` training and all 4 eval conditions (`A–D`). |
| Special token IDs (`0..3`) | **PASS** | `<pad>: 0`, `<bos>: 1`, `<eos>: 2`, `<unk>: 3` in `vocab.json` and `SubwordTokenizer.{pad_id, bos_id, eos_id, unk_id}` for all 12 tokenizers. |
| UTF-8 byte fallback (`<0x00>..<0xFF>`) | **PASS** | All 256 byte tokens present (`missing_byte_tokens_count == 0`); `byte_fallback: true` in `meta.json` & `tokenizer.json`; `actual_vocab_size == requested_vocab_size` (`8000` or `16000`) for all 12. |
| Whitespace preservation (`prepend_scheme="never"`) | **PASS** | `Metaspace(prepend_scheme="never")` in both `pre_tokenizer` and `decoder` (`Sequence([ByteFallback, Metaspace(prepend_scheme="never")])`). Exact round-trip on `"hello"`, `" hello"`, `"a  b"`, `"hello "`. |
| Deterministic canonical encoding (`dropout_p=0.0`) | **PASS** | Repeated `encode(..., dropout_p=0.0)` calls produce bit-identical IDs on all 12 tokenizers. |
| Stochastic BPE-dropout (`dropout_p=0.1`) | **PASS** | Unseeded `encode(..., dropout_p=0.1)` yields 6–10 unique segmentations per 10 draws; seeded `encode(..., dropout_p=0.1, seed=42)` is deterministic and differs from `seed=43`. |
| NFC round-trip (edge cases + corpora) | **PASS** | **0** mismatches on NFD combining marks, Devanagari+ZWJ, Tamil+ZWNJ, Bengali+4-byte emoji, and **0** mismatches across 71,928 corpus sentences (143,856 canonical+perturbed encodes). |

---

## 2. Experimental Protocol Audit (`scripts/run_experiment.py`)

### [P1-1] Coupled `src` / `tgt` PRNG Stream in `_encode_pairs`
* **Location:** [run_experiment.py](file:///E:/INDIC-MT/scripts/run_experiment.py#L32-L36)
* **Observation:**
  ```python
  for idx, (src, tgt) in enumerate(raw_pairs):
      pair_seed = None if seed is None else seed + idx
      src_ids = tok.encode(src, dropout_p=dropout_p, seed=pair_seed)[: max_seq_len - 2]
      tgt_ids = tok.encode(tgt, dropout_p=dropout_p, seed=pair_seed)[: max_seq_len - 2]
  ```
  Both `src` and `tgt` are encoded using the **exact same** `pair_seed = seed + idx`, initializing `random.Random(pair_seed)` identically for source and target in every sentence pair.
* **Impact:** Source and target BPE-dropout decisions are correlated at early merge steps rather than drawn from independent PRNG streams.
* **Recommendation (Wave B):** Use distinct per-side seeds, e.g., `src_seed = seed + 2 * idx` and `tgt_seed = seed + 2 * idx + 1` (or incorporate `epoch` and side into a deterministic seed mixer).

### [P1-2] Seed Collision Between Training `epoch=0` and Evaluation `perturbation_seed`, Plus Duplicate `epoch=0` Encoding
* **Location:** [run_experiment.py](file:///E:/INDIC-MT/scripts/run_experiment.py#L50-L62), [trainer.py](file:///E:/INDIC-MT/src/training/trainer.py#L400-L401), [evaluate.py](file:///E:/INDIC-MT/src/evaluation/evaluate.py#L394)
* **Observation:**
  1. `run_training` passes `seed=run_spec["seed"]` (`42`) at line 50, and `_on_epoch_start(epoch)` uses `seed=run_spec["seed"] + epoch * 1_000_003`. At `epoch=0`, `Trainer.train` calls `on_epoch_start(0)`, which recomputes the exact same `seed=42` encoding already computed at line 50.
  2. At `epoch=0`, training pair `idx` uses `42 + idx`. During evaluation (`evaluate_condition`), test sample `idx` uses `perturbation_seed + idx = 42 + idx`.
* **Impact:** While `train.jsonl` and `flores200/devtest` are disjoint datasets (no data leakage), training `epoch=0` and perturbed evaluation share the exact same PRNG seed sequence `42 + idx`, and `epoch=0` encoding work is duplicated at startup.
* **Recommendation (Wave B):** Offset training perturbation seeds away from evaluation `perturbation_seed` (e.g., `(run_spec["seed"] + 1) * 10_000_000 + epoch * 1_000_003`) and skip redundant pre-encoding when `on_epoch_start` is provided (or guard `epoch == 0` in `_on_epoch_start`).

### [P2-1] Per-Epoch BPE-Dropout (`_on_epoch_start`) & Pure-Python Encoding Throughput
* **Location:** [run_experiment.py](file:///E:/INDIC-MT/scripts/run_experiment.py#L53-L62), [bpe_tokenizer.py](file:///E:/INDIC-MT/src/tokenization/bpe_tokenizer.py#L42-L95)
* **Observation:** BPE-dropout is applied **once per epoch** via `_on_epoch_start(self.epoch)`, not per-iteration/batch. Within any single epoch, each sentence pair has a static segmentation; variation occurs only across epoch boundaries. Additionally, seeded dropout (`_encode_pieces_seeded`) runs a pure-Python `O(L^2)` merge loop per word (`_bpe_encode_word`), taking ~35.7s for ~72k short/medium encodes in our audit.
* **Impact:** On `full` (100,000 sentence pairs), re-encoding `src + tgt` (200,000 sequences) at the start of every epoch incurs substantial CPU overhead (~100s/epoch) while still leaving intra-epoch batches static.
* **Recommendation (Wave B):** Document per-epoch semantics clearly or move seeded/step-indexed dropout to batch collation if per-iteration stochasticity is desired.

### [P3-1] Post-Dropout Sequence Truncation to `max_seq_len - 2` (`126`)
* **Location:** [run_experiment.py](file:///E:/INDIC-MT/scripts/run_experiment.py#L34-L35)
* **Observation:** `[: max_seq_len - 2]` is applied *after* BPE-dropout. Since `dropout_p=0.1` increases token counts by ~13%–24%, sentences near the 126-token boundary lose slightly more trailing tokens under `bpe_dropout` than `canonical`.

---

## 3. Perturbation Effectiveness (`train_sample` & `flores_dev`; `devtest` Untouched)

Evaluated with `dropout_p=0.1`, `seed=42 + idx` against canonical `dropout_p=0.0` on:
- **`train_sample`**: first 2,000 sentence pairs from `data/processed/{pilot,full}/{hi,ta,bn}/train.jsonl`
- **`flores_dev`**: all 997 sentence pairs from `data/raw/flores200/dev_{hi,ta,bn}.jsonl`

### 3.1 `flores_dev` (997 sentences per language, Target Indic & Source English)

| Config | Side | Var. Rate | Canon Mean Tok | Pert Mean Tok | Δ Tok (%) | Canon Fertility (Corp / Sent μ±σ) | Pert Fertility (Corp / Sent μ±σ) | NFC Mismatch / `<unk>` |
|---|---|---:|---:|---:|---:|---|---|---:|
| `pilot_hi_v8000` | `src` (en) | 98.50% | 36.69 | 42.62 | +16.16% | 1.75 / 1.76±0.29 | 2.03 / 2.04±0.31 | 0 / 0 |
| `pilot_hi_v8000` | `tgt` (hi) | 99.30% | 38.92 | 46.00 | +18.19% | 1.58 / 1.59±0.28 | 1.86 / 1.88±0.29 | 0 / 0 |
| `pilot_hi_v16000` | `src` (en) | 98.50% | 32.12 | 38.66 | +20.37% | 1.53 / 1.54±0.26 | 1.84 / 1.85±0.28 | 0 / 0 |
| `pilot_hi_v16000` | `tgt` (hi) | 99.30% | 34.36 | 41.99 | +22.19% | 1.39 / 1.40±0.24 | 1.70 / 1.71±0.26 | 0 / 0 |
| `pilot_ta_v8000` | `src` (en) | 97.99% | 36.92 | 42.87 | +16.11% | 1.76 / 1.77±0.30 | 2.04 / 2.05±0.31 | 0 / 0 |
| `pilot_ta_v8000` | `tgt` (ta) | 96.79% | 36.66 | 41.27 | +12.59% | 2.27 / 2.28±0.40 | 2.55 / 2.57±0.42 | 0 / 0 |
| `pilot_ta_v16000` | `src` (en) | 98.09% | 32.43 | 38.93 | +20.02% | 1.54 / 1.56±0.26 | 1.85 / 1.87±0.29 | 0 / 0 |
| `pilot_ta_v16000` | `tgt` (ta) | 97.29% | 31.62 | 36.64 | +15.89% | 1.95 / 1.97±0.35 | 2.26 / 2.28±0.38 | 0 / 0 |
| `pilot_bn_v8000` | `src` (en) | 97.89% | 36.64 | 42.40 | +15.71% | 1.74 / 1.76±0.30 | 2.02 / 2.03±0.31 | 0 / 0 |
| `pilot_bn_v8000` | `tgt` (bn) | 97.59% | 35.34 | 41.19 | +16.58% | 1.88 / 1.91±0.37 | 2.19 / 2.21±0.39 | 0 / 0 |
| `pilot_bn_v16000` | `src` (en) | 98.80% | 31.96 | 38.56 | +20.67% | 1.52 / 1.53±0.25 | 1.83 / 1.85±0.27 | 0 / 0 |
| `pilot_bn_v16000` | `tgt` (bn) | 99.20% | 30.52 | 37.07 | +21.46% | 1.62 / 1.65±0.32 | 1.97 / 1.99±0.34 | 0 / 0 |
| `full_hi_v8000` | `src` (en) | 98.19% | 36.76 | 42.48 | +15.56% | 1.75 / 1.76±0.29 | 2.02 / 2.04±0.31 | 0 / 0 |
| `full_hi_v8000` | `tgt` (hi) | 99.30% | 39.06 | 46.01 | +17.78% | 1.58 / 1.60±0.28 | 1.86 / 1.88±0.29 | 0 / 0 |
| `full_hi_v16000` | `src` (en) | 98.40% | 31.98 | 38.45 | +20.23% | 1.52 / 1.53±0.26 | 1.83 / 1.84±0.28 | 0 / 0 |
| `full_hi_v16000` | `tgt` (hi) | 98.80% | 34.27 | 41.84 | +22.07% | 1.39 / 1.40±0.24 | 1.70 / 1.71±0.26 | 0 / 0 |
| `full_ta_v8000` | `src` (en) | 97.99% | 37.17 | 43.05 | +15.82% | 1.77 / 1.78±0.30 | 2.05 / 2.06±0.32 | 0 / 0 |
| `full_ta_v8000` | `tgt` (ta) | 96.69% | 36.74 | 41.47 | +12.88% | 2.27 / 2.29±0.40 | 2.56 / 2.58±0.41 | 0 / 0 |
| `full_ta_v16000` | `src` (en) | 98.09% | 32.25 | 38.88 | +20.56% | 1.53 / 1.55±0.26 | 1.85 / 1.86±0.29 | 0 / 0 |
| `full_ta_v16000` | `tgt` (ta) | 96.59% | 31.46 | 36.58 | +16.28% | 1.94 / 1.96±0.35 | 2.26 / 2.28±0.36 | 0 / 0 |
| `full_bn_v8000` | `src` (en) | 97.99% | 36.75 | 42.75 | +16.33% | 1.75 / 1.76±0.29 | 2.03 / 2.05±0.31 | 0 / 0 |
| `full_bn_v8000` | `tgt` (bn) | 97.79% | 35.48 | 41.31 | +16.44% | 1.89 / 1.91±0.37 | 2.20 / 2.22±0.38 | 0 / 0 |
| `full_bn_v16000` | `src` (en) | 98.60% | 31.85 | 38.40 | +20.55% | 1.52 / 1.53±0.25 | 1.83 / 1.84±0.29 | 0 / 0 |
| `full_bn_v16000` | `tgt` (bn) | 99.00% | 30.38 | 36.92 | +21.53% | 1.61 / 1.64±0.32 | 1.96 / 1.99±0.33 | 0 / 0 |

### 3.2 `train_sample` (2,000 sentences per split)

| Config | Side | Var. Rate | Canon Mean Tok | Pert Mean Tok | Δ Tok (%) | Canon Fertility (Corp / Sent μ±σ) | Pert Fertility (Corp / Sent μ±σ) | NFC Mismatch / `<unk>` |
|---|---|---:|---:|---:|---:|---|---|---:|
| `pilot_hi_v8000` | `src` / `tgt` | 89.55% / 91.30% | 26.22 / 27.19 | 31.05 / 32.40 | +18.42% / +19.16% | 1.64 / 1.54 | 1.95 / 1.83 | 0 / 0 |
| `pilot_hi_v16000` | `src` / `tgt` | 90.80% / 92.35% | 22.44 / 23.64 | 27.74 / 29.38 | +23.63% / +24.31% | 1.41 / 1.34 | 1.74 / 1.66 | 0 / 0 |
| `pilot_ta_v8000` | `src` / `tgt` | 79.15% / 75.90% | 17.64 / 17.97 | 20.89 / 20.43 | +18.42% / +13.69% | 1.65 / 2.18 | 1.95 / 2.47 | 0 / 0 |
| `pilot_ta_v16000` | `src` / `tgt` | 80.75% / 77.45% | 15.20 / 15.12 | 18.73 / 17.81 | +23.22% / +17.80% | 1.42 / 1.83 | 1.75 / 2.16 | 0 / 0 |
| `pilot_bn_v8000` | `src` / `tgt` | 79.45% / 78.60% | 18.21 / 17.94 | 21.43 / 21.16 | +17.70% / +17.95% | 1.66 / 1.81 | 1.96 / 2.14 | 0 / 0 |
| `pilot_bn_v16000` | `src` / `tgt` | 81.35% / 80.20% | 15.71 / 15.35 | 19.31 / 18.78 | +22.97% / +22.39% | 1.43 / 1.55 | 1.76 / 1.90 | 0 / 0 |
| `full_hi_v8000` | `src` / `tgt` | 89.50% / 91.45% | 26.58 / 27.44 | 31.25 / 32.79 | +17.57% / +19.49% | 1.66 / 1.55 | 1.95 / 1.85 | 0 / 0 |
| `full_hi_v16000` | `src` / `tgt` | 90.90% / 91.90% | 22.71 / 23.83 | 28.01 / 29.48 | +23.32% / +23.71% | 1.42 / 1.35 | 1.75 / 1.67 | 0 / 0 |
| `full_ta_v8000` | `src` / `tgt` | 79.00% / 76.10% | 17.91 / 18.25 | 21.12 / 20.72 | +17.90% / +13.50% | 1.67 / 2.20 | 1.97 / 2.50 | 0 / 0 |
| `full_ta_v16000` | `src` / `tgt` | 80.30% / 75.90% | 15.43 / 15.39 | 18.89 / 18.19 | +22.43% / +18.15% | 1.44 / 1.86 | 1.76 / 2.20 | 0 / 0 |
| `full_bn_v8000` | `src` / `tgt` | 80.20% / 79.05% | 18.34 / 18.17 | 21.66 / 21.25 | +18.10% / +16.94% | 1.68 / 1.84 | 1.98 / 2.16 | 0 / 0 |
| `full_bn_v16000` | `src` / `tgt` | 82.70% / 80.80% | 15.86 / 15.51 | 19.43 / 18.97 | +22.51% / +22.33% | 1.45 / 1.57 | 1.78 / 1.92 | 0 / 0 |

**Key Observations:**
- BPE-dropout at `p=0.1` is highly effective: **96.6%–99.3%** of `flores_dev` sentences and **75.9%–92.4%** of `train_sample` sentences undergo segmentation changes.
- `v16000` exhibits higher relative token-count growth (+20%–24% on `en`/`hi`/`bn`, +16%–18% on `ta`) than `v8000` (+16%–19% on `en`/`hi`/`bn`, +13%–14% on `ta`) due to deeper merge hierarchies.
- Tamil (`ta`) exhibits the highest baseline fertility (2.27 `v8000`, 1.94–1.95 `v16000` on `flores_dev`) and lowest relative perturbation increase, consistent with agglutinative morphology.

---

## 4. Manifest Verification (`pilot` and `full`)

Both [pilot_experiment_manifest.json](file:///E:/INDIC-MT/artifacts/manifests/pilot_experiment_manifest.json) and [full_experiment_manifest.json](file:///E:/INDIC-MT/artifacts/manifests/full_experiment_manifest.json) were programmatically verified against `generate_experiment_manifest(load_config(...))`:

| Manifest Check | `pilot` | `full` |
|---|---|---|
| Exact match with `generate_experiment_manifest` | **PASS** | **PASS** |
| Training runs count & uniqueness (`3 langs × 2 vocabs × 2 modes`) | **12 / 12** | **12 / 12** |
| Evaluation runs count & uniqueness (`3 langs × 2 vocabs × 4 conds`) | **24 / 24** | **24 / 24** |
| Condition matrix (`A`: canon/canon `0.0`, `B`: drop/canon `0.0`, `C`: canon/pert `0.1`, `D`: drop/pert `0.1`) | **PASS** | **PASS** |
| Checkpoint reuse (`A,C -> canonical/best.pt`; `B,D -> bpe_dropout/best.pt`) | **PASS** | **PASS** |
| Shared `tokenizer_dir` across matched train & eval runs | **PASS** | **PASS** |
| Seeds (`training.seed == 42`, `perturbation_seed == 42`) | **PASS** | **PASS** |
