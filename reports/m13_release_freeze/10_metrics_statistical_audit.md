# Forensic Audit Report: Metrics and Statistical Integrity (`10_metrics_statistical_audit`)

**Auditor:** Agent 8 — Metrics and Statistical Integrity Auditor  
**Scope (Wave A — Read-Only):**
- `E:\INDIC-MT\src\evaluation\metrics.py`
- `E:\INDIC-MT\src\evaluation\evaluate.py`
- `E:\INDIC-MT\src\analysis\stats.py`
- `E:\INDIC-MT\src\analysis\tables.py`
- `E:\INDIC-MT\src\analysis\visualize.py`

**Constraint:** Zero modifications to `src/` in Wave A. All findings are backed by direct code inspection and independent Python verification on synthetic fixtures (`sacrebleu 2.6.0`).

---

## Executive Summary

| Severity | Count | Summary |
| --- | ---: | --- |
| **P0 (Critical)** | 1 | `visualize.py:plot_robustness_comparison` conflates `robustness_gain = (A - C) - (B - D)` with `D - C`, biasing the visual and conceptual definition whenever `B != A`. |
| **P1 (High)** | 3 | Schema mismatch between `evaluate.py` nested metric JSON (`{"score": ...}`) and `stats.py`, `tables.py`, and `visualize.py:generate_experiment_summary` (silently yields `None` / `PENDING` / `—` on real `evaluate.py` outputs); `evaluate.py` counts `len(src_ids)` without filtering `special_ids` (`pad_id`, `bos_id`, `eos_id`) for `src_tokens` / `src_fertility`. |
| **P2 (Medium)** | 1 | `paired_bootstrap_ci` operates on sentence-level score means (`mean(x - y)`) rather than corpus-level BLEU resampling (Koehn, 2004), which is valid for sentence diagnostics but does not equal corpus-BLEU CI. |
| **P3 (Low)** | 3 | `compute_sentence_diagnostics` lacks empty-input validation present in `compute_corpus_bleu`/`compute_corpus_chrfpp`; `evaluate.py` and `perturbation.py` derive per-sentence perturbation seeds differently; `generate_experiment_summary` uses `isinstance(..., (int, float))` (accepts `bool`) and `"—"` instead of `PENDING`. |

---

## Detailed Findings

### P0 — Critical

#### [P0-1] Wrong Robustness Gain Definition (`D - C` vs `(A - C) - (B - D)`) in `visualize.py`
- **Location:** `E:\INDIC-MT\src\analysis\visualize.py` lines 275, 282, 298–300, 343.
- **Observed Code:**
  - Docstring (line 275): `"""Plot robustness loss (A-C vs B-D) and robustness gain (D-C)."""`
  - Column resolution (lines 298–300): `gain_col = _resolve_column(df, ("gain", "robustness_gain", "D_minus_C", "dc_gain"), "robustness gain")`
  - Plot title (line 343): `ax_gain.set_title("Robustness Gain (D - C, Higher is Better)")`
- **Contract Violation:**
  - `src/analysis/stats.py` (lines 8, 74, 97–101) defines:
    $$\text{robustness\_gain} = (A - C) - (B - D) = (D - C) - (B - A)$$
  - `D - C` equals `(A - C) - (B - D)` **only** when `B = A` (zero canonical training effect). On synthetic fixture `{A: 20.0, B: 22.0, C: 15.0, D: 19.0}`, `stats.compute_condition_comparisons` returns `robustness_gain = 2.0`, whereas `D - C = 4.0`, conflating canonical training gain (`B - A = +2.0`) with perturbation robustness gain.
- **Remediation (Wave B):** Update `plot_robustness_comparison` title, docstring, and column aliases to `(A - C) - (B - D)` (removing `D_minus_C` / `dc_gain` aliases or computing `(A - C) - (B - D)` explicitly).

---

### P1 — High

#### [P1-1] Nested-vs-Flat Schema Mismatch Between `evaluate.py` and `stats.py` / `tables.py`
- **Location:**
  - Producer: `E:\INDIC-MT\src\evaluation\evaluate.py` lines 488–505 (`summary["bleu"] = bleu_res`, `summary["chrfpp"] = chrfpp_res`, where both are dicts containing `"score"`, `"signature"`, etc.; `summary` also omits `"language"`, `"vocab_size"`, `"condition"`).
  - Consumers: `E:\INDIC-MT\src\analysis\stats.py` lines 118–125 (`_extract_metric_lookup`); `E:\INDIC-MT\src\analysis\tables.py` lines 107–112, 139–141 (`build_table_4_3_1_rows`).
- **Verification Output:**
  Passing a valid `evaluate.py` summary dict (`{"language": "hi", "vocab_size": 8000, "condition": "A", "bleu": {"score": 24.5, ...}, "chrfpp": {"score": 51.2, ...}}`) directly into `compute_grouped_comparisons` and `build_table_4_3_1_rows` produced:
  ```text
  Schema mismatch -> stats A: None table Cond A (BLEU): PENDING
  ```
  Because `_is_valid_number({"score": 24.5, ...})` is `False`, all completed runs are silently dropped by `stats.py` and rendered as `PENDING` by `tables.py` unless an external adapter flattens them first.
- **Remediation (Wave B):** Support both flat numeric values and nested `{"score": ...}` dicts in `_extract_metric_lookup` (`stats.py`) and `build_table_4_3_1_rows` (`tables.py`).

#### [P1-2] `generate_experiment_summary` Fails to Parse `evaluate.py` Metric JSONs
- **Location:** `E:\INDIC-MT\src\analysis\visualize.py` lines 483–486.
- **Observed Code:**
  ```python
  bleu = data.get("bleu", data.get("sacrebleu"))
  chrf = data.get("chrfpp", data.get("chrf++", data.get("chrf")))
  bleu_str = f"{float(bleu):.2f}" if isinstance(bleu, (int, float)) else "—"
  chrf_str = f"{float(chrf):.2f}" if isinstance(chrf, (int, float)) else "—"
  ```
- **Impact:** Because `evaluate.py` writes `data["bleu"]` and `data["chrfpp"]` as nested dicts (`{"score": ...}`), `isinstance(bleu, (int, float))` is always `False`, so `generate_experiment_summary` marks the run `status = "completed"` while printing `"—"` for both BLEU and chrF++.
- **Remediation (Wave B):** Extract `val["score"]` when `val` is a `Mapping` and validate with `_is_valid_number` (excluding `bool` and `NaN`/`inf`).

#### [P1-3] `evaluate.py` Does Not Exclude `special_ids` (`<pad>`, `<bos>`, `<eos>`) from `src_tokens` / Fertility Numerator
- **Location:** `E:\INDIC-MT\src\evaluation\evaluate.py` lines 377, 410, 470, 482.
- **Observed Code:**
  Line 377 defines `special_ids = {pad_id, bos_id, eos_id}`, which is used for `_verify_nfc_roundtrip` and `_decode_ids`, but line 410 records:
  ```python
  src_token_counts.append(len(src_ids))
  ```
- **Impact:**
  - For `src/tokenization/bpe_tokenizer.py:SubwordTokenizer.encode()`, `<bos>`, `<eos>`, and `<pad>` are not added to `src_ids`, so `len(src_ids)` currently equals the subword token count.
  - However, `evaluate_condition` explicitly supports generic tokenizers via `_encode_source` and `_get_special_token_id`. Any tokenizer whose `encode()` prepends/appends `<bos>`/`<eos>` (e.g., HuggingFace `PreTrainedTokenizer` with default `add_special_tokens=True`) will have special tokens included in `src_tokens` and `src_fertility`, inflating fertility.
- **Remediation (Wave B):** Filter special tokens when counting: `sum(1 for tid in src_ids if tid not in special_ids)`.

---

### P2 — Medium

#### [P2-1] `paired_bootstrap_ci` Resamples Sentence-Level Scores, Not Corpus-Level BLEU
- **Location:** `E:\INDIC-MT\src\analysis\stats.py` lines 202–279.
- **Observation:** `paired_bootstrap_ci` computes `mean(x - y)` over per-sentence scores (`sentence_bleu`, `sentence_chrfpp`) with `n_resamples` bootstrap draws. It correctly includes `metadata["uncertainty_scope"] = "test_set_sampling_only"` and an explicit warning that it is not a substitute for multi-seed training variance.
- **Limitation:** Because corpus BLEU is a nonlinear ratio of corpus-aggregated n-gram precisions and brevity penalty (not the mean of sentence BLEUs), a CI on mean sentence-BLEU differences does not equal a Koehn (2004) corpus-BLEU paired bootstrap CI.
- **Remediation (Wave B):** Document this distinction explicitly in the docstring (e.g., "sentence-level score mean difference, not corpus-BLEU bootstrap") or optionally add a corpus-level `paired_corpus_bleu_bootstrap_ci` helper if corpus-BLEU CIs are reported.

---

### P3 — Low

#### [P3-1] Empty-Input Validation Inconsistency in `metrics.py`
- **Location:** `E:\INDIC-MT\src\evaluation\metrics.py` lines 60–86.
- **Observation:** `compute_corpus_bleu` and `compute_corpus_chrfpp` call `_validate_parallel_texts` (raising `ValueError` on empty lists), whereas `compute_sentence_diagnostics` only checks `len(hypotheses) != len(references)` and returns `[]` on empty inputs.

#### [P3-2] Perturbation Seed Derivation Difference Between `evaluate.py` and `perturbation.py`
- **Location:** `E:\INDIC-MT\src\evaluation\evaluate.py` line 394 (`seed=perturbation_seed + idx`) vs `E:\INDIC-MT\src\tokenization\perturbation.py` line 26 (`sentence_seed = rng.randrange(0, 2**31)`).
- **Observation:** Both are deterministic, but using different per-sentence seed schedules means fertility/predictions from `evaluate_condition(..., infer_mode="perturbed")` will not match `generate_perturbed_corpus` / `compute_fertility` token-for-token for the same base `seed`.

#### [P3-3] `bool` Acceptance and `"—"` vs `PENDING` in `visualize.py:generate_experiment_summary`
- **Location:** `E:\INDIC-MT\src\analysis\visualize.py` lines 485–492.
- **Observation:** `isinstance(True, (int, float))` evaluates to `True` in Python; also missing runs render `"—"` in the BLEU/chrF++ cells rather than `PENDING_TOKEN`.

---

## Independent Verification Summary

All core mathematical and statistical routines were independently verified against `sacrebleu 2.6.0` and standard-library calculations on synthetic Indic/English fixtures:

| Check | Result | Observed Evidence |
| --- | --- | --- |
| Corpus BLEU (`sacrebleu.metrics.BLEU`) | **PASS** | Exact match (`41.3394`, sig `nrefs:1\|case:mixed\|eff:no\|tok:13a\|smooth:exp\|version:2.6.0`) |
| Corpus chrF++ (`CHRF(word_order=2)`) | **PASS** | Exact match (`67.0346`, sig `nrefs:1\|case:mixed\|eff:yes\|nc:6\|nw:2\|space:no\|version:2.6.0`) |
| Fertility (`compute_text_fertility`) | **PASS** | `11 / 5 = 2.2`; zero-word edge case returns `0.0` |
| `B-A`, `A-C`, `B-D`, `(A-C)-(B-D)` (`stats.py`) | **PASS** | Exact match; `None`/`NaN`/`inf`/`bool` propagate `None` (never `0.0`) |
| `PENDING` missing-result handling (`tables.py`) | **PASS** | Missing, `NaN`, `inf`, and `bool` entries render as `PENDING` |
| `paired_bootstrap_ci` & `aggregate_seed_runs` | **PASS** | `mean_diff=3.0`, `CI=(1.6, 4.4)`, `p=0.0`; `ddof=1` `std=1.0`; explicit `test_set_sampling_only` metadata |
| Reference alignment & NFC (`evaluate.py`) | **PASS** | Verified by inspection: `sorted_indices` (line 415) restores `hyp_id_lists[orig_idx]` (lines 443, 448); `_normalize_nfc` applied to `src`, `ref`, `hyp` |
| `evaluate.py` -> `stats.py` / `tables.py` schema | **FAIL (P1-1)** | Nested `{"score": ...}` dict yields `None` in `stats.py` and `PENDING` in `tables.py` |
| `visualize.py` `plot_robustness_comparison` | **FAIL (P0-1)** | Defines gain as `D - C` instead of `(A - C) - (B - D)` |
