# Dataset Provenance & Scientific Leakage Audit (M1.3 Release Freeze)

**Audit Target:** `E:\INDIC-MT` (`src/data/`, `data/raw/`, `data/processed/`, `artifacts/manifests/`, `docs/`)  
**Auditor Role:** Agent 4 — Dataset Provenance & Scientific Leakage Auditor (Wave A Read-Only Forensic Audit)  
**Audit Date:** 2026-11-28  
**Overall Verdict:** **PASS WITH MINOR PROVENANCE DISCLOSURES (0 P0, 0 P1, 2 P2, 2 P3)**

---

## Executive Summary

All datasets, preprocessing pipelines, FLORES-200 decontamination, deterministic `seed=42` sampling, SHA-256 checksums, and condition-level data sharing have been forensically verified on disk. **Zero P0 (blocking) or P1 (high-severity) leakage or integrity defects were found.** Two **P2** provenance/documentation gaps were identified regarding upstream Samanantar revision pinning (`main` / `0.0.0` instead of an immutable Hub commit SHA) and explicit disclosure that the `100k` (`full`) and `20k` (`pilot`) subsets were sampled from the first `150,000` streamed rows rather than uniformly across all ~49.7M Samanantar rows. Two **P3** transparency items document `pilot`/`full` pair overlap (~88.6%–94.0%) and confirm that M1.2's `devtest` inspection was **post-freeze verification** rather than tuning on `devtest`.

| Severity | ID | Finding Summary | Status |
|---|---|---|---|
| **P2** | `PROV-01` | Samanantar `requested_revision: "main"` and `revision: "0.0.0"` (builder version, not immutable HF commit SHA) | Mitigated by local raw SHA-256 cache; document & pin SHA on future re-acquisition |
| **P2** | `PROV-02` | `100k` / `20k` subsets sampled from first `150,000` streamed rows (not uniform over ~49.7M rows); under-documented in `docs/` | Disclose prefix-stream sampling frame in paper & docs |
| **P3** | `ISO-01` | `pilot` (`20k`) and `full` (`100k`) share 88.56%–93.99% pairs (`random.Random(42).sample` on same `clean_pool`); artifacts remain strictly isolated | Informational only (expected behavior; `pilot` is smoke-only) |
| **P3** | `EVAL-01` | M1.2 `devtest` inspection (0 `<unk>` / 0 NFC mismatches) occurred *after* byte-fallback fix on `dev` and tokenizer freeze | Post-freeze verification (not tuning on `devtest`); disclose accurately |

---

## 1. SHA-256 & File Integrity Verification

All 15 raw and processed dataset files were hashed directly from disk and compared against [`artifacts/manifests/data_acquisition_summary.json`](../../artifacts/manifests/data_acquisition_summary.json). **15/15 SHA-256 checksums and line counts matched exactly.**

### 1.1 Raw Samanantar (`data/raw/samanantar/`)

| Language | File | Rows (`id`) | Size (bytes) | Verified SHA-256 | Matches Summary |
|---|---|---:|---:|---|---|
| `hi` | `data/raw/samanantar/hi.jsonl` | 150,000 (`0..149999`) | 56,505,828 | `aea1130363539ff512efaa36046330f68115c0dc5a136fd9c7e580777fff5405` | **PASS** |
| `ta` | `data/raw/samanantar/ta.jsonl` | 150,000 (`0..149999`) | 46,515,052 | `9db4e153291cad4a1bfd900a58e2f265d02f0e7fbd93fc43d3cf413809948ae3` | **PASS** |
| `bn` | `data/raw/samanantar/bn.jsonl` | 150,000 (`0..149999`) | 42,099,734 | `944391b4cfa8627dda44dabea7ac94e7f734a8d556641043b95e2c624c74a6de` | **PASS** |

### 1.2 Raw FLORES-200 (`data/raw/flores200/`)

| File | Rows | Verified SHA-256 | Matches Summary |
|---|---:|---|---|
| `dev_hi.jsonl` | 997 | `5dc340cb059dbe7452f0c673795d29a56c2eecd0524438dd4e057520b9e1575a` | **PASS** |
| `dev_ta.jsonl` | 997 | `2285e5a0227d94810fd47ae490d5ccb866ba646397aa4a14cfd59592762d1ffa` | **PASS** |
| `dev_bn.jsonl` | 997 | `4a87ac69f5a62dd6dfc4b3728610b8369426bf069b6408df44cc43d94080d357` | **PASS** |
| `devtest_hi.jsonl` | 1,012 | `66d8bbe1ead8da260aab844ba8bff9e8c607e58c2d856774432f5c40900e3a14` | **PASS** |
| `devtest_ta.jsonl` | 1,012 | `5a7736064bb9847ac92e41612219f203d58376cda269f519c9bcfd29ae5a17c7` | **PASS** |
| `devtest_bn.jsonl` | 1,012 | `0cb6e9bb715d20ce9257b6742cfbc50b1322c6508dcfa728f1b2521941c85799` | **PASS** |

### 1.3 Processed Training Splits (`data/processed/{pilot,full}/*/train.jsonl`)

| Split | Lang | Rows | Size (bytes) | Verified SHA-256 | Matches Summary |
|---|---|---:|---:|---|---|
| `pilot` | `hi` | 20,000 | 7,128,609 | `cdfa8d10a5204546ce50d459de3aff6f58f11a8488fb480ecc890fbba8e0a0c4` | **PASS** |
| `pilot` | `ta` | 20,000 | 5,824,045 | `0a6c1a2e1159745c74388f01dadaba998d3db5cdfb3d21d2dc4ea59e42dbfd96` | **PASS** |
| `pilot` | `bn` | 20,000 | 5,249,329 | `c2380f94ad0f82ab45f11676dd17af9481b2987a92a0a3f1a8caf7cd6c488994` | **PASS** |
| `full` | `hi` | 100,000 | 35,671,696 | `86f9946ba90ba1945158fd6d3eccd467b4d98a5303e9bd6607689c5592b90599` | **PASS** |
| `full` | `ta` | 100,000 | 29,210,124 | `1cb8e6f269eebf80a3a7cd98fca1e53d8413c5b6b7235483d79890a7e046078b` | **PASS** |
| `full` | `bn` | 100,000 | 26,257,692 | `0c5570f4d942c41257b4bb93ba15f7e0b0deafb160b3ccbd7fa89d05e0e20a43` | **PASS** |

---

## 2. Detailed Forensic Findings

### 2.1 Upstream Samanantar Revision & Prefix-Stream Sampling (`PROV-01`, `PROV-02` — P2)

1. **Mutable Revision (`PROV-01`):**
   - [`configs/pilot.yaml`](../../configs/pilot.yaml) (`L17`) and [`configs/full.yaml`](../../configs/full.yaml) (`L17`) set `samanantar_revision: main`.
   - [`data/raw/samanantar/{hi,ta,bn}_provenance.json`](../../data/raw/samanantar/hi_provenance.json) record `"requested_revision": "main"` and `"revision": "0.0.0"`. In [`src/data/acquire.py`](../../src/data/acquire.py) (`L182`), `resolved_revision = str(getattr(info, "version", None) or revision)` captures the HuggingFace `DatasetInfo.version` string (`0.0.0`), **not** an immutable 40-character HuggingFace Hub Git commit SHA.
   - **Impact:** Local reproducibility is **preserved** because the raw `150,000`-row JSONL files are cached on disk with verified SHA-256 checksums. However, re-running `acquire_samanantar` against `main` in the future is not pinned to an immutable commit SHA.
2. **Prefix-Stream Sampling Frame (`PROV-02`):**
   - `acquire_samanantar` streams `ai4bharat/samanantar` (`split="train"`) sequentially and stops at `max_rows=150000` (overriding the CLI default `--pool-size 300000` in `acquire.py:L470`). Verified raw IDs in `hi.jsonl`, `ta.jsonl`, and `bn.jsonl` are contiguous `0..149999`.
   - `preprocess_samanantar` then samples `20,000` (`pilot`) or `100,000` (`full`) pairs from the filtered/decontaminated `150,000`-row prefix pool (`148,832` `hi`, `144,824` `ta`, `148,843` `bn`) rather than uniformly from the full ~49.7M-row Samanantar corpus.
   - **Documentation Gap:** While `data_acquisition_summary.json` and `*_provenance.json` record `row_count: 150000` and `max_rows: 150000`, neither `docs/scientific_audit.md` nor `docs/real_data_audit.md` explicitly notes that the `100k` training sets are drawn from the first `150k` streamed rows (which may reflect the domain composition of Samanantar's leading shards).
   - **Recommended Remediation:** Disclose this exact sampling frame in the final paper/model card and release notes; in future data-acquisition updates, resolve and record the HuggingFace Hub commit SHA via `huggingface_hub.HfApi().dataset_info(...)`.

### 2.2 Determinism, Normalization, Deduplication, Length Filtering & Decontamination (PASS)

Re-running the exact [`src/data/preprocess.py`](../../src/data/preprocess.py) pipeline in memory with `seed=42` on `data/raw/samanantar/{hi,ta,bn}.jsonl` reproduced **100% identical ordered `(src, tgt)` pair lists** (`exact_ordered_pair_match=True`) for all 6 processed `train.jsonl` files (`pilot` and `full` × `hi`, `ta`, `bn`).

| Split | Lang | Raw Rows | After NFC + Dedup | After Length Filter | Contamination Removed | Sampled | Exact Ordered Match (`seed=42`) | Non-NFC / Dups / Len-Fail | Near-Contam (`full`) |
|---|---|---:|---:|---:|---:|---:|:---:|---:|---:|
| `pilot` | `hi` | 150,000 | 149,983 | 148,832 | 0 | 20,000 | **True** | 0 / 0 / 0 | — |
| `full` | `hi` | 150,000 | 149,983 | 148,832 | 0 | 100,000 | **True** | 0 / 0 / 0 | 0 |
| `pilot` | `ta` | 150,000 | 149,999 | 144,824 | 0 | 20,000 | **True** | 0 / 0 / 0 | — |
| `full` | `ta` | 150,000 | 149,999 | 144,824 | 0 | 100,000 | **True** | 0 / 0 / 0 | 0 |
| `pilot` | `bn` | 150,000 | 149,952 | 148,844 | 1 | 20,000 | **True** | 0 / 0 / 0 | — |
| `full` | `bn` | 150,000 | 149,952 | 148,844 | 1 | 100,000 | **True** | 0 / 0 / 0 | 0 |

#### Forensic Inspection of the 1 Bengali Contamination Pair
- **Matched FLORES-200 Record:** `data/raw/flores200/devtest_bn.jsonl`, `id=150` (exact English `src` match).
- **Samanantar `bn` Pair (Removed):**
  - `src`: `"The medical charity Mangola, Medecines Sans Frontieres and the World Health Organisation say it is the worst outbreak recorded in the country."`
  - `tgt`: `"চিকিৎসা সম্পর্কিত চ্যারিটি ম্যাঙ্গোলা, মেডিসিনস স্যান্স ফ্রন্টিয়ারেস এবং বিশ্ব স্বাস্থ্য সংস্থা জানিয়েছে যে এটি দেশের সর্ববৃহৎ মহামারীর ঘটনা।"`
- **FLORES-200 `devtest_bn.jsonl` (`id=150`) Pair:**
  - `src`: `"The medical charity Mangola, Medecines Sans Frontieres and the World Health Organisation say it is the worst outbreak recorded in the country."`
  - `tgt`: `"মেডিকেল চ্যারিটি ম্যাঙ্গোলা, মেডিসিনস সানস ফ্রন্টিয়ার এবং বিশ্ব স্বাস্থ্য সংস্থা অনুযায়ী এটি দেশে নথিভুক্ত সবচেয়ে ভয়ঙ্কর প্রাদুর্ভাব।"`
- **Audit Assessment:** Decontamination correctly removed this pair based on exact English `src` match (`src in flores_texts`), preventing `devtest` English source leakage into Bengali training data even though the Bengali target translations differed. Zero exact or case/punctuation-stripped overlaps remain in any `full/*/train.jsonl`.

### 2.3 Pilot/Full Isolation & Shared Training Data Across Matched Conditions (`ISO-01` — P3)

- **Matched Conditions (`A`, `B`, `C`, `D`):** Inspected [`artifacts/manifests/pilot_experiment_manifest.json`](../../artifacts/manifests/pilot_experiment_manifest.json) and [`artifacts/manifests/full_experiment_manifest.json`](../../artifacts/manifests/full_experiment_manifest.json). For every `(language, vocab_size)` cell, all 4 conditions (`A`, `B`, `C`, `D`) point to the exact same `data_dir` and `tokenizer_dir`, with `A`/`C` reusing `canonical/best.pt` and `B`/`D` reusing `bpe_dropout/best.pt`.
- **Pilot/Full Artifact Isolation:** `pilot` and `full` use disjoint `data/processed/{pilot,full}/`, `artifacts/tokenizers/{pilot,full}/`, `run_id`, `eval_id`, `checkpoint_dir`, `prediction_path`, and `metrics_path`.
- **Pilot/Full Example Overlap (`ISO-01` — P3):** Because both splits call `random.Random(42).sample(clean_pool, N)` on the same `clean_pool`, `pilot` (`20k`) and `full` (`100k`) share:
  - `hi`: **18,787 / 20,000 (93.94%)**
  - `ta`: **17,713 / 20,000 (88.56%)**
  - `bn`: **18,798 / 20,000 (93.99%)**
  This is expected behavior for Python's `random.sample` across different sample sizes and poses no scientific issue because `pilot` is a pipeline-qualification split, never compared against `full` as an independent dataset.

### 2.4 Assessment of M1.2 `devtest` Inspection (`EVAL-01` — P3)

Forensic timeline verified via file modification timestamps and Git history (`a7c36d4` -> `62c091e` -> `b0ba383`):
1. **`2026-11-27 17:41:18` (`docs/real_data_audit.md`, M1.1):** Agent 4 audited tokenization **only** on `train_sample` and FLORES `dev` (`devtest` was not touched), discovering `0.004%–0.111%` `<unk>` rates and 4 leading-space rows in `dev_hi.jsonl`.
2. **`2026-11-28 02:51:13` (`src/tokenization/bpe_tokenizer.py`):** Byte fallback (`<0x00>..<0xFF>`) and `Metaspace(prepend_scheme="never")` were implemented in response to the `dev` findings.
3. **`2026-11-28 02:52:20` (`artifacts/tokenizers/`):** All 12 tokenizers were retrained and frozen.
4. **`2026-11-28 02:56:38` (`docs/scientific_audit.md`, M1.2):** Agent 7 ran a read-only CPU check across all 12 frozen tokenizers on both `dev` and `devtest` to confirm **0 `<unk>` tokens** and **0 NFC round-trip mismatches**. No tokenizer parameter, merge rule, vocabulary, or model weight was modified after inspecting `devtest`.

**Conclusion:** M1.2's `devtest` inspection constituted **post-freeze verification** of a lossless-encoding invariant, **not tuning on `devtest`**. Accurate disclosure in the methodology section is recommended so reviewers know `devtest` was read on CPU solely for post-freeze lossless-encoding verification.

---

## 3. Recommended Remediation Summary

1. **[P2 — `PROV-02`] Document Prefix-Stream Sampling:** Explicitly state in the paper's Dataset section and `docs/` that `100k` (`full`) and `20k` (`pilot`) training sets were sampled (`seed=42`) from the first `150,000` streamed rows of `ai4bharat/samanantar` rather than uniformly across all ~49.7M rows.
2. **[P2 — `PROV-01`] Pin Immutable Hub Commit SHA (Future/Wave B):** Update `src/data/acquire.py` (when `src/` edits are permitted in Wave B) to resolve and record the immutable HuggingFace Hub commit SHA in `*_provenance.json` alongside `revision`.
3. **[P3 — `EVAL-01`] Disclose M1.2 Post-Freeze `devtest` Verification:** Note in the release/methodology documentation that M1.2's `devtest` read-only check verified 0 `<unk>` and 0 NFC round-trip mismatches *after* byte-fallback was fixed on `dev` and tokenizers were frozen.
