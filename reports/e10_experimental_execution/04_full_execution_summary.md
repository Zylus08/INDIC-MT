# Full Matrix Execution Summary (E1.0-C / E1.1)

**Status:** `FULL MATRIX PARTIALLY COMPLETED` (`2 / 12` training runs, `4 / 24` evaluation runs, `1 / 6` matched groups verified).

## Completed Group 1: Hindi 8k (`hi`, `v8000`, `seed=42`)
- **Tokenizer Fingerprint:** `10aae9eb620c8845307047750976e47e27e6c7a4b0d90e8f88eae83aa4136b3c`
- **Training (`configs/full.yaml`, `fp16`, `4096×2`, `20,000` steps):**
  - `full_hi_v8000_canonical_s42`: `train_loss=3.8030`, `best_val_loss=3.5259` (`val_ppl=33.98`), `71,031,275` non-pad tgt tokens, `2.50 h` (`8,992.0 s`), `0` OOM recoveries, `5` AMP overflow skips, `best.pt` SHA-256 `a8502c70620879f67c75a8ca3bb62e8ae34f291d42d025f64ce23a1d531f26f0`.
  - `full_hi_v8000_bpe_dropout_s42`: `train_loss=4.3167`, `best_val_loss=3.7787` (`val_ppl=43.76`), `82,253,919` non-pad tgt tokens, `14.41 h` wall (`51,883.9 s`, includes overnight laptop sleep/resume + per-epoch CPU re-encoding), `0` OOM recoveries, `5` AMP overflow skips, `best.pt` SHA-256 `52e35d084c7dcff8275f6f8cdd311a8d32e5a3208c62b399f5a800d3ded86fdd`.
- **FLORES-200 `devtest` (`1,012` sentences, `beam_width=4`):**
  - **A (Canonical/Canonical):** `BLEU = 5.06`, `chrF++ = 25.03`, `src_fertility = 1.773`
  - **B (Dropout/Canonical):** `BLEU = 3.53`, `chrF++ = 21.72`, `src_fertility = 1.773`
  - **C (Canonical/Perturbed):** `BLEU = 3.52`, `chrF++ = 22.16`, `src_fertility = 2.047`
  - **D (Dropout/Perturbed):** `BLEU = 3.04`, `chrF++ = 20.56`, `src_fertility = 2.047`
- **Comparisons:**
  - Training-time effect (`B - A`): `-1.54` BLEU, `-3.32` chrF++
  - Canonical robustness loss (`A - C`): `1.54` BLEU, `2.87` chrF++
  - BPE-dropout robustness loss (`B - D`): `0.48` BLEU, `1.16` chrF++
  - Robustness gain (`(A - C) - (B - D)`): `+1.06` BLEU, `+1.72` chrF++

## Pending Groups (`5 / 6`)
- `bn v8000`, `ta v8000`, `hi v16000`, `bn v16000`, `ta v16000` (`PENDING` — awaiting student initiation).
