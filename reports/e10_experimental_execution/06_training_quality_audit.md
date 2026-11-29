# Training Quality Audit (E1.0)

**Status:** `PENDING AUTHORIZED STUDENT EXECUTION`

Once training runs begin, inspect `artifacts/checkpoints/<run_id>/train_log.jsonl` for:
- Finite `loss` and `val_loss` (zero `NaN`/`Inf`).
- Expected LR warmup (`1..warmup_steps`) and inverse-sqrt decay.
- `oom_recovery` and `amp_overflow_skip` counts.
- `total_non_pad_tgt_tokens`, `total_non_pad_src_tokens`, and `total_samples_processed` matched across conditions.
