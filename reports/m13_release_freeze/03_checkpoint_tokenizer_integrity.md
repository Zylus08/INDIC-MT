# Checkpoint & Tokenizer Compatibility Forensic Audit (`M1.3` Release Freeze)

**Auditor:** Agent 1 — Checkpoint & Tokenizer Compatibility Auditor  
**Scope:** Wave A Read-Only Forensic Audit (`src/training/trainer.py`, `scripts/run_experiment.py`, `src/tokenization/bpe_tokenizer.py`, `artifacts/checkpoints/pilot_qual_hi_v8000/`, `artifacts/tokenizers/pilot/hi/v8000/`, `artifacts/manifests/inference_benchmark.json`)  
**Date:** 2026-11-28  
**Status:** Complete — **BLOCKING P0 ISSUES FOUND**

---

## 1. Executive Summary

A read-only forensic audit of checkpointing, training resume, evaluation loading, and tokenizer serialization revealed **two P0 integrity failures**:

1. **Zero Cryptographic Binding Between Checkpoints and Tokenizers (P0-1):** Neither `Trainer.save_checkpoint`, `Trainer.resume_from_checkpoint`, `run_experiment.run_training`, `run_experiment.run_evaluation`, nor `SubwordTokenizer` computes, stores, or verifies a SHA-256 fingerprint of the tokenizer artifacts (`vocab.json`, `merges.txt`, `meta.json`, special tokens, `byte_fallback`, `prepend_scheme`, `normalization`). Compatibility is checked *only* implicitly via PyTorch tensor shapes (`(vocab_size, d_model)`). Any two tokenizers with the same `vocab_size` silently pass `load_state_dict` even when their token-ID mappings are completely incompatible.
2. **Confirmed Pre-M1.2 / Post-M1.2 Mismatch in `inference_benchmark.json` (P0-2):** `artifacts/manifests/inference_benchmark.json` (generated `2026-11-28 03:22:24`) evaluated the **pre-M1.2** checkpoint `artifacts/checkpoints/pilot_qual_hi_v8000/last.pt` (trained `2026-11-28 00:06:47`) using the **post-M1.2** `artifacts/tokenizers/pilot/hi/v8000` tokenizer (overwritten in-place at `2026-11-28 02:51:50–02:51:51` with `byte_fallback=true` and `prepend_scheme="never"`). Because both tokenizers share `vocab_size = 8000`, `load_state_dict` succeeded without error, while every token ID mapping diverged—collapsing measured quality to `BLEU = 0.0026–0.0159` and `chrF++ = 1.6277–1.7115`.

---

## 2. Detailed Findings

### [P0-1] No Cryptographic Tokenizer Fingerprint Stored or Verified in Checkpoints

- **Locations:**
  - `src/training/trainer.py`: `Trainer.save_checkpoint` (L295–315), `Trainer.resume_from_checkpoint` (L317–335)
  - `scripts/run_experiment.py`: `run_training` (L40–81), `run_evaluation` (L84–112)
  - `src/tokenization/bpe_tokenizer.py`: `train_bpe_tokenizer` (L105–191), `SubwordTokenizer` (L194–374)
- **Evidence:**
  - `Trainer.save_checkpoint` writes `model`, `optimizer`, `scheduler`, `scaler`, `step`, `epoch`, `epoch_batch_idx`, `best_val_loss`, `rng_state`, `config`, `optimization_budget`, and `run_metadata`.
  - `config["tokenizer"]` only records `TokenizerConfig` hyperparameters (`vocab_sizes`, `dropout_p`, `perturbation_seed`, `min_frequency`, `special_tokens`, `shared_vocab`, `output_dir`)—not the trained vocabulary, merge rules, or any digest of them.
  - `run_training` passes `run_metadata={"run_id": run_spec["run_id"], "dropout_p": dropout_p}` and does not attach any tokenizer hash or `meta.json` snapshot.
  - `Trainer.resume_from_checkpoint` restores weights/optimizer/scheduler/RNG without checking `config`, `optimization_budget`, or tokenizer identity.
  - `run_evaluation` loads `SubwordTokenizer.from_dir(eval_spec["tokenizer_dir"])`, constructs `Seq2SeqTransformer(tok.vocab_size, tok.vocab_size, config=cfg.model)`, and calls `model.load_state_dict(state_dict)` with no metadata or fingerprint verification.
- **Root Cause:** Tokenizer identity was assumed to be uniquely determined by `(language, vocab_size)` and directory path, with tensor shape equality acting as the sole runtime guard.
- **Impact:** Silent vocabulary-embedding corruption on both `resume_from_checkpoint` (if a tokenizer is regenerated mid-experiment) and `run_evaluation` (if a checkpoint is paired with a regenerated or wrong-mode tokenizer of identical `vocab_size`).
- **Recommended Remediation:**
  1. Add `compute_tokenizer_fingerprint(tokenizer_dir)` / `SubwordTokenizer.fingerprint` (SHA-256 over canonical JSON of `vocab.json`, `merges.txt`, and normalized `meta.json` fields: `special_tokens`, `unk_token`, `byte_fallback`, `prepend_scheme`, `normalization`).
  2. Persist `tokenizer_fingerprint` (and `tokenizer_meta` / `special_token_ids`) inside `Trainer.save_checkpoint` payload (via `run_metadata` or a dedicated top-level `"tokenizer_fingerprint"` key).
  3. Enforce strict verification in `Trainer.resume_from_checkpoint` and `run_experiment.run_evaluation` (raising `ValueError` on mismatch, with an explicit `allow_missing_fingerprint=False` default so legacy pre-M1.3 checkpoints cannot silently bypass verification in release runs).

---

### [P0-2] Confirmed Pre-M1.2 Checkpoint Paired with Post-M1.2 Tokenizer in `inference_benchmark.json`

- **Locations:**
  - `artifacts/checkpoints/pilot_qual_hi_v8000/last.pt` (and `best.pt`, `train_log.jsonl`)
  - `artifacts/tokenizers/pilot/hi/v8000/{vocab.json,merges.txt,meta.json,tokenizer.json}`
  - `artifacts/manifests/pilot_qualification.json`
  - `artifacts/manifests/inference_benchmark.json`
- **Forensic Timeline (Observed Filesystem Timestamps):**
  | Timestamp | Artifact | Event |
  | :--- | :--- | :--- |
  | `2026-11-27 17:34:44` | `artifacts/tokenizers/pilot/hi/v8000/*` | Original pre-M1.2 tokenizer created (`CreationTime`). |
  | `2026-11-28 00:06:46–00:06:47` | `artifacts/checkpoints/pilot_qual_hi_v8000/{best,last}.pt` | Trained to step 200 against **pre-M1.2** `v8000` tokenizer (`best_val_loss = 6.8468`, `val_ppl = 940.865`). |
  | `2026-11-28 00:15:23` | `artifacts/manifests/pilot_qualification.json` | M1.1 qualification report recorded using pre-M1.2 tokenizer. |
  | `2026-11-28 02:51:50–02:51:51` | `artifacts/tokenizers/pilot/hi/v8000/*` | **In-place overwrite** (`LastWriteTime`) during M1.2 with `byte_fallback=True`, `prepend_scheme="never"`, and 256 byte tokens `<0x00>..<0xFF>` at IDs `7744..7999`. |
  | `2026-11-28 03:22:24` | `artifacts/manifests/inference_benchmark.json` | M1.2 inference benchmark loaded `pilot_qual_hi_v8000/last.pt` with the **newly overwritten** `pilot/hi/v8000` tokenizer. |
- **Verification Details:**
  - `pilot_qual_hi_v8000/last.pt` contains `src_embedding.weight: (8000, 256)`, `tgt_embedding.weight: (8000, 256)`, `output_projection.weight: (8000, 256)`, `step: 200`, `epoch: 1`, `best_val_loss: 6.846799674019984`, `run_metadata: {'qualification_resume': True}`.
  - `artifacts/tokenizers/pilot/hi/v8000/meta.json` has `"actual_vocab_size": 8000`, `"byte_fallback": true`, `"prepend_scheme": "never"`.
  - `artifacts/tokenizers/pilot/hi/v8000/vocab.json` has `len(vocab) == 8000` with 256 `<0x00>..<0xFF>` tokens occupying IDs `7744..7999` (trained via `trainer_vocab_size = 8000 - 256 = 7744`).
  - Because both pre-M1.2 and post-M1.2 tokenizers have `vocab_size = 8000`, `model.load_state_dict` succeeded silently despite incompatible IDs:
    - IDs `7744..7999` changed from BPE subword merges (pre-M1.2) to raw UTF-8 byte tokens (post-M1.2).
    - `prepend_scheme` changed from `"always"` to `"never"`, altering `▁` prefixing and BPE merge counts/ranks across the entire vocabulary.
  - Result in `inference_benchmark.json`: `bleu = 0.0159`, `chrfpp = 1.6277` (100 dev sentences) and `bleu = 0.0026`, `chrfpp = 1.7115` (997 dev sentences).
- **Root Cause:** M1.2 regenerated all 6 pilot tokenizers (`artifacts/tokenizers/pilot/{hi,ta,bn}/v{8000,16000}`) in-place without invalidating or isolating pre-M1.2 checkpoints, and `inference_benchmark.json` reused `pilot_qual_hi_v8000/last.pt` without a fingerprint check.
- **Recommended Remediation:**
  1. Mark `artifacts/checkpoints/pilot_qual_hi_v8000/` as **pre-M1.2 / quarantined** (do not use for any M1.2/M1.3 quality evaluation).
  2. Annotate or regenerate `inference_benchmark.json` if quality metrics are reported from it (throughput/VRAM numbers are unaffected by token-ID permutation, but `bleu`/`chrfpp` are invalid).
  3. Re-run pilot qualification on the post-M1.2 `byte_fallback=True` tokenizer once Wave B fingerprint guards are in place.

---

### [P1-1] In-Place Tokenizer Regeneration Overwrites Active Artifacts Without Versioning or Guard

- **Location:** `src/tokenization/bpe_tokenizer.py`: `train_bpe_tokenizer` (L105–191)
- **Evidence:** `out_path.mkdir(parents=True, exist_ok=True)` unconditionally overwrites `vocab.json`, `merges.txt`, `tokenizer.json`, and `meta.json` in `output_dir`, and `meta.json` does not store a `fingerprint` or `created_at` timestamp.
- **Impact:** Any existing checkpoint trained against `output_dir` becomes silently orphaned whenever `train_bpe_tokenizer` is re-run (e.g., config tweak, seed change, or data update).
- **Recommended Remediation:** Store `fingerprint` (SHA-256) in `meta.json` upon save; optionally emit a warning or refuse to overwrite if `meta.json` already exists with a different fingerprint unless `overwrite=True` is explicitly passed.

---

### [P2-1] `run_evaluation` Does Not Validate Special Token IDs or Checkpoint Config Consistency

- **Location:** `scripts/run_experiment.py`: `run_evaluation` (L84–112)
- **Evidence:** `run_evaluation` builds `Seq2SeqTransformer` from `cfg.model` and `tok.vocab_size`, then loads `ckpt["model"]` without verifying that `ckpt["config"]["model"]` matches `cfg.model` or that `pad_id`/`bos_id`/`eos_id`/`unk_id` match what the checkpoint was trained with.
- **Recommended Remediation:** Validate `tokenizer_fingerprint` (which covers `special_tokens`) and assert `ckpt["config"]["model"] == cfg.model` (or `asdict(cfg.model)`) on load.

---

### [P3-1] `SubwordTokenizer` Dual-Source Loading (`tokenizer.json` vs `vocab.json` + `merges.txt`) Lacks Consistency Check

- **Location:** `src/tokenization/bpe_tokenizer.py`: `SubwordTokenizer.__init__` (L231–257)
- **Evidence:** Canonical encoding uses `Tokenizer.from_file(tokenizer.json)` when present, whereas `_encode_pieces_seeded` and `_get_hf_dropout_tokenizer` reconstruct BPE from `vocab.json`, `merges.txt`, and `meta.json`. If `tokenizer.json` is edited or stale relative to `vocab.json`/`merges.txt`, canonical and dropout encoding can silently diverge.
- **Recommended Remediation:** Include `tokenizer.json` (or assert `self._canonical_tokenizer.get_vocab() == self.vocab`) during initialization and fingerprint computation.

---

## 3. Summary Table

| ID | Severity | Component | Issue | Blocking Release? |
| :--- | :--- | :--- | :--- | :--- |
| **P0-1** | **P0** | `trainer.py`, `run_experiment.py`, `bpe_tokenizer.py` | No SHA-256 tokenizer fingerprint computed, stored, or verified in checkpoints | **Yes** |
| **P0-2** | **P0** | `pilot_qual_hi_v8000/last.pt` vs `inference_benchmark.json` | Pre-M1.2 checkpoint evaluated with post-M1.2 `byte_fallback` tokenizer (`BLEU=0.0026–0.0159`) | **Yes** |
| **P1-1** | **P1** | `bpe_tokenizer.py` | `train_bpe_tokenizer` overwrites existing tokenizer artifacts in-place without `fingerprint` in `meta.json` | Recommended for M1.3 |
| **P2-1** | **P2** | `run_experiment.py` | `run_evaluation` does not verify `ckpt["config"]["model"]` or special token IDs | Recommended for M1.3 |
| **P3-1** | **P3** | `bpe_tokenizer.py` | No consistency check between `tokenizer.json` and `vocab.json`/`merges.txt` | Low |
