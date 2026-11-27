# Real Data Integrity Audit (`E:\INDIC-MT`)

**Audit Date:** 2026-11-27  
**Python Environment:** `E:\INDIC-MT\.venv\Scripts\python.exe` (`tokenizers==0.22.2`, `numpy==1.26.4`)  
**Machine-Readable Metrics:** [`artifacts/manifests/real_data_audit.json`](../artifacts/manifests/real_data_audit.json)  
**Audit Parameters:** `seed=42`, `dropout_p=0.1`, `train_sample_size=1000` pairs, `max_seq_len=128` (`max_content_tokens=126` before `<bos>`/`<eos>`)

---

## Executive Summary

| Audit Pillar | Status | Key Measured Result |
|---|---|---|
| 1. Unicode NFC Normalization | **PASS** | `0` non-NFC `src` or `tgt` strings across all FLORES-200 `dev`/`devtest` splits and all `pilot`/`full` `train.jsonl` files. |
| 2. Deduplication & `seed=42` Sampling | **PASS** | `0` exact `(src, tgt)` duplicates in all splits; exact counts `20,000` (`pilot`) and `100,000` (`full`) with `seed=42` in all manifests. |
| 3. FLORES-200 Contamination Removal | **PASS** | `0` overlap (exact pair, normalized pair, `src`-only, and `tgt`-only) between any `train.jsonl` and FLORES-200 `dev`/`devtest`. |
| 4. Canonical vs. BPE-Dropout Tokenization | **PASS (with OOV note)** | `0` `<unk>` and `0` NFC round-trip mismatches on all `train_sample` splits. On `flores_dev`, `<unk>` rate is `0.004%–0.111%` due to rare OOV characters (plus 4 leading-space rows in `dev_hi.jsonl` stripped by `Metaspace`). Truncation at `>128` is `0.00%–0.10%` on `flores_dev` and `0.00%–0.70%` on `train_sample`. |
| 5. Condition Tokenizer Equivalence | **PASS** | All 12 tokenizers (`pilot`/`full` × `hi`/`ta`/`bn` × `v8000`/`v16000`) have identical `vocab.json`/`merges.txt` vs. `tokenizer.json`, and experiment manifests map conditions `A`/`B`/`C`/`D` to the exact same `tokenizer_dir`. |

---

## 1. FLORES-200 Raw Splits (`data/raw/flores200/`)

| Language | Split | Count | Non-NFC (`src` / `tgt`) | Empty (`src` / `tgt`) | Exact Pair Duplicates |
|---|---|---:|---:|---:|---:|
| `hi` | `dev` | 997 | 0 / 0 | 0 / 0 | 0 |
| `hi` | `devtest` | 1,012 | 0 / 0 | 0 / 0 | 0 |
| `ta` | `dev` | 997 | 0 / 0 | 0 / 0 | 0 |
| `ta` | `devtest` | 1,012 | 0 / 0 | 0 / 0 | 0 |
| `bn` | `dev` | 997 | 0 / 0 | 0 / 0 | 0 |
| `bn` | `devtest` | 1,012 | 0 / 0 | 0 / 0 | 0 |

---

## 2. Processed Train Splits, Deduplication & Contamination (`data/processed/`)

All processed `train.jsonl` files match their target sample counts (`20,000` for `pilot`, `100,000` for `full`), report `seed=42` and `normalization="NFC"` in `manifest.json`, and have zero remaining FLORES-200 contamination.

| Split | Lang | Actual / Expected | `after_norm_dedup` | `after_length_filter` | `contamination_removed` (manifest) | Non-NFC (`src`/`tgt`) | Exact Pair Dups | FLORES Overlap (`pair` / `norm_pair` / `src` / `tgt`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pilot` | `hi` | 20,000 / 20,000 | 149,983 | 148,832 | 0 | 0 / 0 | 0 | 0 / 0 / 0 / 0 |
| `pilot` | `ta` | 20,000 / 20,000 | 149,999 | 144,824 | 0 | 0 / 0 | 0 | 0 / 0 / 0 / 0 |
| `pilot` | `bn` | 20,000 / 20,000 | 149,952 | 148,844 | 1 | 0 / 0 | 0 | 0 / 0 / 0 / 0 |
| `full` | `hi` | 100,000 / 100,000 | 149,983 | 148,832 | 0 | 0 / 0 | 0 | 0 / 0 / 0 / 0 |
| `full` | `ta` | 100,000 / 100,000 | 149,999 | 144,824 | 0 | 0 / 0 | 0 | 0 / 0 / 0 / 0 |
| `full` | `bn` | 100,000 / 100,000 | 149,952 | 148,844 | 1 | 0 / 0 | 0 | 0 / 0 / 0 / 0 |

---

## 3. Tokenizer Definitions & Condition Equivalence (`artifacts/tokenizers/`)

Every tokenizer directory contains `vocab.json`, `merges.txt`, `tokenizer.json`, and `meta.json` with exact special token IDs `{"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}`. In both `pilot_experiment_manifest.json` and `full_experiment_manifest.json`, all 4 conditions (`A`, `B`, `C`, `D`) for each `(language, vocab_size)` point to the exact same `tokenizer_dir`, guaranteeing identical `vocab.json` and `merges.txt` between canonical and BPE-dropout conditions.

| Split | Lang | Vocab | Actual Size | Merges | `vocab.json == tokenizer.json` | `merges.txt == tokenizer.json` | Conditions A/B/C/D Share Dir |
|---|---|---|---:|---:|:---:|:---:|:---:|
| `pilot` | `hi` | `v8000` | 8,000 | 7,686 | True | True | True |
| `pilot` | `hi` | `v16000` | 16,000 | 15,686 | True | True | True |
| `pilot` | `ta` | `v8000` | 8,000 | 7,771 | True | True | True |
| `pilot` | `ta` | `v16000` | 16,000 | 15,771 | True | True | True |
| `pilot` | `bn` | `v8000` | 8,000 | 7,675 | True | True | True |
| `pilot` | `bn` | `v16000` | 16,000 | 15,675 | True | True | True |
| `full` | `hi` | `v8000` | 8,000 | 7,511 | True | True | True |
| `full` | `hi` | `v16000` | 16,000 | 15,511 | True | True | True |
| `full` | `ta` | `v8000` | 8,000 | 7,488 | True | True | True |
| `full` | `ta` | `v16000` | 16,000 | 15,488 | True | True | True |
| `full` | `bn` | `v8000` | 8,000 | 7,356 | True | True | True |
| `full` | `bn` | `v16000` | 16,000 | 15,356 | True | True | True |

---

## 4. Canonical (`dropout_p=0.0`) vs. BPE-Dropout (`dropout_p=0.1`, `seed=42`) Tokenization

### 4.1 Round-Trip & `<unk>` Rate Findings

- **Training Sample (`train_sample`, 1,000 pairs per split/lang):** `0` `<unk>` tokens and `0` NFC round-trip mismatches across all 12 tokenizers for both canonical and BPE-dropout modes.
- **FLORES-200 `dev` (997 pairs per lang):**
  - Rare out-of-vocabulary characters in FLORES-200 produce a small number of `<unk>` tokens (`2–35` tokens out of `30k–45k`, i.e., `0.004%–0.111%`), which is identical in count between canonical and BPE-dropout.
  - Because `<unk>` is lossy, those sentences fail exact string round-trip (`decode(encode(x)) == NFC(x)`).
  - Additionally, 4 target sentences in `dev_hi.jsonl` (rows `56`, `111`, `244`, `288`) begin with a leading ASCII space `' '`, which `Metaspace` strips on decode even without `<unk>`.
  - **Operational Note:** `src.tokenization.perturbation.generate_perturbed_corpus` asserts `decoded == expected_nfc`; callers running it on raw `flores_dev` should be aware of OOV `<unk>` characters and those 4 leading-space rows in `dev_hi.jsonl`.

### 4.2 Pilot Tokenization Metrics (`pilot`)

| Lang | Vocab | Corpus | Side | NFC Mis (C / D) | `<unk>` Rate (C / D) | Len Mean / p50 / p95 / p99 / Max (Canonical) | Len Mean / p50 / p95 / p99 / Max (Dropout) | Trunc >128 (C / D) | Trunc >126 (C / D) | Fertility (C / D) | Seg Var Rate |
|---|---|---|---|---:|---:|---|---|---:|---:|---:|---:|
| `hi` | `v8000` | `flores_dev` | `src` | 29 / 29 | 0.097% / 0.083% | 36.08 / 34.0 / 58.0 / 71.0 / 98 | 42.17 / 40.0 / 68.0 / 82.0 / 105 | 0.00% / 0.00% | 0.00% / 0.00% | 1.717 / 2.007 | 98.70% |
| `hi` | `v8000` | `flores_dev` | `tgt` | 22 / 22 | 0.050% / 0.042% | 38.27 / 36.0 / 64.0 / 78.0 / 105 | 45.55 / 44.0 / 75.2 / 91.0 / 120 | 0.00% / 0.00% | 0.00% / 0.00% | 1.551 / 1.846 | 98.80% |
| `hi` | `v8000` | `train_sample` | `src` | 0 / 0 | 0.000% / 0.000% | 26.23 / 21.0 / 63.0 / 93.0 / 162 | 31.20 / 25.0 / 75.0 / 106.0 / 180 | 0.30% / 0.70% | 0.40% / 0.80% | 1.620 / 1.927 | 89.90% |
| `hi` | `v8000` | `train_sample` | `tgt` | 0 / 0 | 0.000% / 0.000% | 26.58 / 22.0 / 63.1 / 90.0 / 161 | 31.98 / 26.0 / 76.0 / 106.0 / 182 | 0.30% / 0.40% | 0.30% / 0.40% | 1.513 / 1.820 | 91.20% |
| `hi` | `v16000` | `flores_dev` | `src` | 29 / 29 | 0.111% / 0.092% | 31.64 / 30.0 / 51.0 / 62.1 / 79 | 38.29 / 37.0 / 63.0 / 75.0 / 100 | 0.00% / 0.00% | 0.00% / 0.00% | 1.506 / 1.822 | 98.80% |
| `hi` | `v16000` | `flores_dev` | `tgt` | 22 / 22 | 0.056% / 0.046% | 33.76 / 32.0 / 55.2 / 69.0 / 92 | 41.73 / 40.0 / 68.2 / 84.0 / 109 | 0.00% / 0.00% | 0.00% / 0.00% | 1.368 / 1.691 | 99.40% |
| `hi` | `v16000` | `train_sample` | `src` | 0 / 0 | 0.000% / 0.000% | 22.48 / 18.0 / 55.0 / 80.0 / 150 | 27.90 / 22.0 / 66.0 / 98.1 / 168 | 0.10% / 0.30% | 0.10% / 0.50% | 1.388 / 1.723 | 91.00% |
| `hi` | `v16000` | `train_sample` | `tgt` | 0 / 0 | 0.000% / 0.000% | 23.12 / 19.0 / 55.0 / 79.0 / 139 | 28.80 / 23.0 / 68.0 / 97.0 / 165 | 0.20% / 0.30% | 0.20% / 0.30% | 1.316 / 1.639 | 92.60% |
| `ta` | `v8000` | `flores_dev` | `src` | 27 / 27 | 0.088% / 0.076% | 36.38 / 35.0 / 58.2 / 72.0 / 101 | 42.50 / 41.0 / 68.0 / 82.0 / 110 | 0.00% / 0.00% | 0.00% / 0.00% | 1.731 / 2.022 | 98.90% |
| `ta` | `v8000` | `flores_dev` | `tgt` | 15 / 15 | 0.045% / 0.040% | 35.54 / 34.0 / 59.0 / 76.0 / 98 | 40.32 / 38.0 / 66.0 / 81.0 / 106 | 0.00% / 0.00% | 0.00% / 0.00% | 2.196 / 2.491 | 95.69% |
| `ta` | `v8000` | `train_sample` | `src` | 0 / 0 | 0.000% / 0.000% | 17.95 / 11.0 / 49.0 / 81.0 / 165 | 21.44 / 14.0 / 61.0 / 92.0 / 180 | 0.10% / 0.10% | 0.10% / 0.10% | 1.607 / 1.919 | 80.30% |
| `ta` | `v8000` | `train_sample` | `tgt` | 0 / 0 | 0.000% / 0.000% | 17.98 / 12.0 / 48.0 / 73.0 / 189 | 20.80 / 15.0 / 54.0 / 81.0 / 195 | 0.10% / 0.30% | 0.10% / 0.30% | 2.077 / 2.403 | 78.50% |
| `ta` | `v16000` | `flores_dev` | `src` | 27 / 27 | 0.100% / 0.084% | 31.99 / 31.0 / 52.0 / 65.0 / 81 | 38.43 / 37.0 / 61.0 / 75.1 / 99 | 0.00% / 0.00% | 0.00% / 0.00% | 1.522 / 1.829 | 98.60% |
| `ta` | `v16000` | `flores_dev` | `tgt` | 15 / 15 | 0.052% / 0.044% | 30.84 / 29.0 / 51.2 / 65.1 / 80 | 36.07 / 35.0 / 59.2 / 75.1 / 92 | 0.00% / 0.00% | 0.00% / 0.00% | 1.906 / 2.229 | 97.19% |
| `ta` | `v16000` | `train_sample` | `src` | 0 / 0 | 0.000% / 0.000% | 15.52 / 10.0 / 43.0 / 70.0 / 142 | 19.16 / 13.0 / 52.0 / 80.0 / 153 | 0.10% / 0.10% | 0.10% / 0.10% | 1.389 / 1.715 | 82.50% |
| `ta` | `v16000` | `train_sample` | `tgt` | 0 / 0 | 0.000% / 0.000% | 15.27 / 11.0 / 40.0 / 62.0 / 144 | 18.36 / 13.0 / 48.0 / 73.0 / 167 | 0.10% / 0.10% | 0.10% / 0.10% | 1.764 / 2.121 | 79.10% |
| `bn` | `v8000` | `flores_dev` | `src` | 27 / 27 | 0.083% / 0.071% | 36.07 / 34.0 / 58.2 / 71.0 / 94 | 42.20 / 41.0 / 68.0 / 82.0 / 106 | 0.00% / 0.00% | 0.00% / 0.00% | 1.716 / 2.008 | 97.99% |
| `bn` | `v8000` | `flores_dev` | `tgt` | 17 / 17 | 0.049% / 0.042% | 34.51 / 33.0 / 57.0 / 72.0 / 90 | 40.74 / 39.0 / 66.0 / 83.0 / 101 | 0.00% / 0.00% | 0.00% / 0.00% | 1.834 / 2.165 | 97.89% |
| `bn` | `v8000` | `train_sample` | `src` | 0 / 0 | 0.000% / 0.000% | 18.35 / 11.0 / 51.0 / 89.0 / 145 | 21.66 / 14.0 / 60.0 / 101.0 / 159 | 0.10% / 0.10% | 0.10% / 0.30% | 1.635 / 1.931 | 80.10% |
| `bn` | `v8000` | `train_sample` | `tgt` | 0 / 0 | 0.000% / 0.000% | 17.87 / 12.0 / 49.0 / 88.0 / 124 | 21.11 / 14.0 / 56.0 / 100.0 / 138 | 0.00% / 0.40% | 0.00% / 0.40% | 1.789 / 2.113 | 79.80% |
| `bn` | `v16000` | `flores_dev` | `src` | 27 / 27 | 0.095% / 0.079% | 31.58 / 30.0 / 51.0 / 64.0 / 78 | 38.25 / 37.0 / 63.0 / 74.1 / 86 | 0.00% / 0.00% | 0.00% / 0.00% | 1.503 / 1.820 | 98.50% |
| `bn` | `v16000` | `flores_dev` | `tgt` | 17 / 17 | 0.057% / 0.047% | 29.87 / 28.0 / 49.0 / 61.0 / 73 | 36.48 / 35.0 / 59.0 / 75.0 / 93 | 0.00% / 0.00% | 0.00% / 0.00% | 1.588 / 1.939 | 98.50% |
| `bn` | `v16000` | `train_sample` | `src` | 0 / 0 | 0.000% / 0.000% | 15.91 / 10.0 / 44.0 / 78.0 / 127 | 19.54 / 13.0 / 52.0 / 95.0 / 143 | 0.00% / 0.10% | 0.10% / 0.10% | 1.418 / 1.742 | 81.80% |
| `bn` | `v16000` | `train_sample` | `tgt` | 0 / 0 | 0.000% / 0.000% | 15.19 / 10.0 / 42.0 / 75.0 / 109 | 18.77 / 12.0 / 50.0 / 93.0 / 129 | 0.00% / 0.10% | 0.00% / 0.10% | 1.520 / 1.879 | 82.60% |

### 4.3 Full Tokenization Metrics (`full`)

| Lang | Vocab | Corpus | Side | NFC Mis (C / D) | `<unk>` Rate (C / D) | Len Mean / p50 / p95 / p99 / Max (Canonical) | Len Mean / p50 / p95 / p99 / Max (Dropout) | Trunc >128 (C / D) | Trunc >126 (C / D) | Fertility (C / D) | Seg Var Rate |
|---|---|---|---|---:|---:|---|---|---:|---:|---:|---:|
| `hi` | `v8000` | `flores_dev` | `src` | 4 / 4 | 0.022% / 0.019% | 36.13 / 34.0 / 58.0 / 72.0 / 97 | 42.28 / 40.0 / 68.2 / 81.1 / 108 | 0.00% / 0.00% | 0.00% / 0.00% | 1.719 / 2.012 | 98.40% |
| `hi` | `v8000` | `flores_dev` | `tgt` | 5 / 5 | 0.005% / 0.004% | 38.24 / 37.0 / 62.0 / 78.0 / 106 | 45.61 / 43.0 / 75.2 / 89.1 / 129 | 0.00% / 0.10% | 0.00% / 0.10% | 1.549 / 1.848 | 98.60% |
| `hi` | `v8000` | `train_sample` | `src` | 0 / 0 | 0.000% / 0.000% | 26.30 / 21.0 / 64.0 / 97.0 / 133 | 31.11 / 24.0 / 74.0 / 112.0 / 170 | 0.10% / 0.40% | 0.10% / 0.40% | 1.639 / 1.939 | 90.60% |
| `hi` | `v8000` | `train_sample` | `tgt` | 0 / 0 | 0.000% / 0.000% | 26.65 / 21.0 / 64.0 / 93.0 / 138 | 32.18 / 25.0 / 74.0 / 110.0 / 170 | 0.20% / 0.60% | 0.30% / 0.60% | 1.516 / 1.830 | 93.50% |
| `hi` | `v16000` | `flores_dev` | `src` | 4 / 4 | 0.025% / 0.021% | 31.48 / 30.0 / 51.0 / 62.2 / 78 | 37.97 / 36.0 / 61.0 / 73.1 / 93 | 0.00% / 0.00% | 0.00% / 0.00% | 1.498 / 1.806 | 98.90% |
| `hi` | `v16000` | `flores_dev` | `tgt` | 5 / 5 | 0.006% / 0.005% | 33.66 / 32.0 / 54.0 / 69.0 / 91 | 41.57 / 40.0 / 68.0 / 85.0 / 121 | 0.00% / 0.00% | 0.00% / 0.00% | 1.364 / 1.684 | 98.60% |
| `hi` | `v16000` | `train_sample` | `src` | 0 / 0 | 0.000% / 0.000% | 22.52 / 17.0 / 56.0 / 81.0 / 116 | 27.89 / 22.0 / 67.0 / 100.0 / 147 | 0.00% / 0.20% | 0.00% / 0.20% | 1.404 / 1.739 | 91.70% |
| `hi` | `v16000` | `train_sample` | `tgt` | 0 / 0 | 0.000% / 0.000% | 23.29 / 18.0 / 55.0 / 82.0 / 123 | 29.05 / 23.0 / 67.0 / 97.0 / 152 | 0.00% / 0.30% | 0.00% / 0.40% | 1.325 / 1.652 | 92.90% |
| `ta` | `v8000` | `flores_dev` | `src` | 25 / 25 | 0.068% / 0.059% | 36.62 / 35.0 / 59.2 / 72.0 / 98 | 42.64 / 41.0 / 70.2 / 83.0 / 106 | 0.00% / 0.00% | 0.00% / 0.00% | 1.742 / 2.029 | 97.89% |
| `ta` | `v8000` | `flores_dev` | `tgt` | 15 / 15 | 0.042% / 0.037% | 35.71 / 34.0 / 59.0 / 76.0 / 100 | 40.47 / 38.0 / 67.0 / 84.0 / 106 | 0.00% / 0.00% | 0.00% / 0.00% | 2.207 / 2.501 | 95.69% |
| `ta` | `v8000` | `train_sample` | `src` | 0 / 0 | 0.000% / 0.000% | 16.90 / 11.0 / 48.0 / 77.1 / 137 | 20.10 / 13.0 / 59.0 / 90.0 / 152 | 0.20% / 0.30% | 0.20% / 0.30% | 1.643 / 1.954 | 79.70% |
| `ta` | `v8000` | `train_sample` | `tgt` | 0 / 0 | 0.000% / 0.000% | 16.80 / 12.0 / 46.0 / 69.0 / 120 | 19.24 / 13.5 / 52.0 / 79.0 / 130 | 0.00% / 0.10% | 0.00% / 0.20% | 2.103 / 2.409 | 71.90% |
| `ta` | `v16000` | `flores_dev` | `src` | 25 / 25 | 0.079% / 0.065% | 31.84 / 30.0 / 52.0 / 64.1 / 84 | 38.61 / 37.0 / 62.2 / 78.0 / 96 | 0.00% / 0.00% | 0.00% / 0.00% | 1.515 / 1.837 | 98.70% |
| `ta` | `v16000` | `flores_dev` | `tgt` | 15 / 15 | 0.049% / 0.042% | 30.72 / 29.0 / 51.2 / 65.1 / 82 | 35.90 / 34.0 / 59.0 / 73.0 / 96 | 0.00% / 0.00% | 0.00% / 0.00% | 1.898 / 2.218 | 96.89% |
| `ta` | `v16000` | `train_sample` | `src` | 0 / 0 | 0.000% / 0.000% | 14.64 / 9.0 / 42.0 / 68.0 / 119 | 18.17 / 12.0 / 51.0 / 84.0 / 141 | 0.00% / 0.10% | 0.00% / 0.20% | 1.423 / 1.767 | 80.80% |
| `ta` | `v16000` | `train_sample` | `tgt` | 0 / 0 | 0.000% / 0.000% | 14.34 / 10.0 / 40.0 / 58.0 / 107 | 17.15 / 12.5 / 46.0 / 69.0 / 118 | 0.00% / 0.00% | 0.00% / 0.00% | 1.794 / 2.146 | 76.20% |
| `bn` | `v8000` | `flores_dev` | `src` | 19 / 19 | 0.053% / 0.045% | 36.20 / 35.0 / 59.0 / 71.0 / 94 | 42.15 / 40.0 / 68.0 / 83.0 / 100 | 0.00% / 0.00% | 0.00% / 0.00% | 1.722 / 2.005 | 98.09% |
| `bn` | `v8000` | `flores_dev` | `tgt` | 17 / 17 | 0.049% / 0.042% | 34.67 / 33.0 / 58.0 / 71.0 / 90 | 40.67 / 39.0 / 66.2 / 79.0 / 103 | 0.00% / 0.00% | 0.00% / 0.00% | 1.843 / 2.162 | 97.39% |
| `bn` | `v8000` | `train_sample` | `src` | 0 / 0 | 0.000% / 0.000% | 18.12 / 11.0 / 51.0 / 93.0 / 144 | 21.42 / 13.5 / 63.0 / 108.0 / 159 | 0.40% / 0.50% | 0.40% / 0.60% | 1.665 / 1.969 | 81.40% |
| `bn` | `v8000` | `train_sample` | `tgt` | 0 / 0 | 0.000% / 0.000% | 17.60 / 11.0 / 50.0 / 91.0 / 135 | 20.75 / 14.0 / 57.0 / 102.0 / 167 | 0.30% / 0.50% | 0.30% / 0.60% | 1.814 / 2.138 | 79.80% |
| `bn` | `v16000` | `flores_dev` | `src` | 19 / 19 | 0.061% / 0.050% | 31.44 / 30.0 / 51.0 / 64.0 / 78 | 38.08 / 36.0 / 62.0 / 76.1 / 91 | 0.00% / 0.00% | 0.00% / 0.00% | 1.496 / 1.812 | 98.50% |
| `bn` | `v16000` | `flores_dev` | `tgt` | 17 / 17 | 0.057% / 0.047% | 29.71 / 28.0 / 50.0 / 62.0 / 72 | 36.39 / 35.0 / 59.0 / 77.0 / 93 | 0.00% / 0.00% | 0.00% / 0.00% | 1.579 / 1.934 | 97.89% |
| `bn` | `v16000` | `train_sample` | `src` | 0 / 0 | 0.000% / 0.000% | 15.68 / 10.0 / 45.0 / 82.0 / 120 | 19.15 / 12.0 / 55.0 / 94.0 / 145 | 0.00% / 0.30% | 0.00% / 0.30% | 1.442 / 1.761 | 81.30% |
| `bn` | `v16000` | `train_sample` | `tgt` | 0 / 0 | 0.000% / 0.000% | 15.11 / 10.0 / 43.0 / 76.0 / 122 | 18.39 / 12.0 / 53.0 / 89.0 / 160 | 0.00% / 0.30% | 0.00% / 0.40% | 1.557 / 1.895 | 79.90% |
