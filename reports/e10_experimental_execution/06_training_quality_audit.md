# Training Quality Audit (E1.1 — Hindi 8k)

- **`full_hi_v8000_canonical_s42`:** `20,000` steps completed; `train_loss` converged `8.7660 → 3.8030`; `val_loss` improved monotonically to `3.5259` (`val_ppl=33.98`); `0` NaN/Inf losses; `0` OOM recoveries; `5` `amp_overflow_skip` events cleanly handled; peak VRAM `928.85 MB`.
- **`full_hi_v8000_bpe_dropout_s42`:** `20,000` steps completed; `train_loss` converged to `4.3167`; `val_loss` improved to `3.7787` (`val_ppl=43.76`); `0` NaN/Inf losses; `0` OOM recoveries; `5` `amp_overflow_skip` events cleanly handled; peak VRAM `928.98 MB`.
- **Budget Note:** BPE-dropout processed `82.25M` non-pad target tokens vs `71.03M` for canonical (`+15.8%`) under the same `20,000`-step / `batch_tokens=4096×2` budget due to higher subword fertility.
