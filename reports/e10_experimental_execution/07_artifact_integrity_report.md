# Artifact Integrity Report (E1.0-A Preflight)

- **Datasets:** All `15` raw & processed JSONL files (`3` Samanantar raw, `6` FLORES-200 `dev`/`devtest`, `3` `pilot` train, `3` `full` train) verified via SHA-256.
- **Tokenizers:** All `12` BPE tokenizers (`pilot`/`full` × `hi`/`ta`/`bn` × `8000`/`16000`) verified; `meta.json["fingerprint"]` backfilled and matched against `compute_tokenizer_fingerprint()`.
- **Quarantine:** `artifacts/checkpoints/pilot_qual_hi_v8000/QUARANTINED_PRE_M12.txt` confirmed present.
- **Assessed Artifacts:** `artifacts/metrics/` and `artifacts/predictions/` contain `.gitkeep` only (`0` completed runs).
