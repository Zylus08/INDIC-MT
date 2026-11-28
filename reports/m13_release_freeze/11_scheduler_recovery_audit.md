# M13 Wave A Forensic Audit: Scheduler & Crash Recovery

**Auditor:** Agent 9 (Scheduler and Crash-Recovery Auditor)  
**Scope (Read-Only):**
- `scripts/run_scheduler.py`
- `scripts/run_experiment.py`
- `src/training/trainer.py`
- `src/evaluation/evaluate.py`
- Supporting references: `src/utils/manifest.py`, `src/utils/hardware.py`, `src/training/batching.py`, `configs/pilot.yaml`, `configs/full.yaml`, `artifacts/manifests/pilot_qualification.json`

---

## Executive Summary

The experiment scheduler, manifest generator, and trainer implement solid foundational primitives: deterministic A/C and B/D checkpoint sharing, strict `pilot` vs `full` path isolation (`validate_experiment_isolation`), atomic checkpoint writes (`save_checkpoint` via `.tmp` + `os.replace`), and deterministic mid-epoch batch skipping (`_epoch_batch_idx` + epoch-seeded `DynamicTokenBatcher`).

However, forensic inspection identified **1 P0 (Critical)**, **4 P1 (High)**, **3 P2 (Medium)**, and **2 P3 (Low)** defects in atomic completion markers, evaluation dependency gating, crash recovery, and ETA accuracy.

| ID | Severity | Component | Summary |
|---|---|---|---|
| **SR-01** | **P0** | `src/evaluation/evaluate.py` | `export_predictions_jsonl` and `export_metrics_json` write directly to final paths without `.tmp` + `os.replace` atomic replacement. |
| **SR-02** | **P1** | `scripts/run_scheduler.py` | `_run_pending_evals` only checks `best.pt` existence, not `is_training_complete` for `train_run_id`—allowing premature evaluation of crashed/incomplete training runs and permanently skipping re-evaluation later. |
| **SR-03** | **P1** | `scripts/run_scheduler.py` | `is_training_complete` does not validate `last.pt` or `best.pt` integrity (`torch.load`) or verify `last.pt["step"] >= max_steps` (trusts `train_log.jsonl` step alone). |
| **SR-04** | **P1** | `scripts/run_scheduler.py` | `is_eval_complete` does not validate `prediction_path` JSONL integrity or line count against `metrics["num_samples"]`. |
| **SR-05** | **P1** | `scripts/run_experiment.py` | `run_training` passes `last.pt` to `resume_from_checkpoint` whenever `last.pt.exists()`, crashing ungracefully if `last.pt` is 0-byte or corrupt. |
| **SR-06** | **P2** | `src/training/trainer.py` | `Trainer._append_log` appends blindly to `train_log.jsonl`; a crash mid-line leaves a partial line that permanently invalidates `_read_train_log_stats` even after training resumes and completes. |
| **SR-07** | **P2** | `scripts/run_scheduler.py` | No PID/file lock prevents concurrent `run_scheduler.py --execute` or `run_experiment.py` processes from racing on the same `run_id`/`eval_id`. |
| **SR-08** | **P2** | `scripts/run_scheduler.py`, `src/utils/hardware.py` | `compute_scheduler_eta` / `estimate_experiment_hours` divides padded `batch_tokens * grad_accum_steps` budget by non-pad `tgt_out` `tokens_per_sec`, overestimating `train_eta_hours` by ~43% on pilot data. |
| **SR-09** | **P3** | `scripts/run_experiment.py`, `src/training/trainer.py` | Direct invocation of `run_experiment.py --mode train` on an already-complete `last.pt` re-runs validation (`last_eval_step = -1`), appends a duplicate `val` log entry, and re-writes `last.pt`. |
| **SR-10** | **P3** | `scripts/run_scheduler.py` | `--languages` and `--vocab-sizes` filters silently produce `0/0` runs with exit code 0 if invalid/unmatched values are passed. |

---

## 1. Training Dependencies, Checkpoint Reuse, Filtering & Isolation

### 1.1 A/C and B/D Checkpoint Reuse & Dependencies
- **Verified:** `src/utils/manifest.py` (`generate_experiment_manifest`, lines 73–120) maps `CONDITION_MATRIX`:
  - Conditions **A** (`canonical`/`canonical`) and **C** (`canonical`/`perturbed`) both reference `train_run_id` for `canonical` and `checkpoint_path = <checkpoint_dir>/<run_id>/best.pt`.
  - Conditions **B** (`bpe_dropout`/`canonical`) and **D** (`bpe_dropout`/`perturbed`) both reference `train_run_id` for `bpe_dropout` and `checkpoint_path = <checkpoint_dir>/<run_id>/best.pt`.
- **Finding [SR-02 | P1]: Missing training-completion gate in `_run_pending_evals`**
  - In `scripts/run_scheduler.py:389-397`, `_run_pending_evals` checks only `if not Path(e["checkpoint_path"]).exists():`.
  - `Trainer._run_validation_step()` saves `best.pt` at every `eval_every_steps` (step 250 in `configs/pilot.yaml`, step 1000 in `configs/full.yaml`).
  - If a training run crashes mid-way (e.g., at step 1000 of 20,000), `best.pt` already exists on disk. Running `run_scheduler.py --eval-only --execute` or `--order eval-first --execute` will evaluate that **incomplete** checkpoint and write `metrics_path` and `prediction_path`.
  - Once `is_eval_complete(e)` becomes `True`, subsequent scheduler runs after training finishes to `max_steps` will `[SKIP]` the evaluation, leaving final metrics computed on an under-trained checkpoint.

### 1.2 `--order`, `--languages`, `--vocab-sizes`
- **`--order` (`train-first` vs `eval-first`)**: `scripts/run_scheduler.py:478-486` executes `_run_pending_evals` before `_run_pending_trains` and again after (`quiet_skip=True`) in `eval-first` mode. Without `SR-02` fixed, `eval-first` is actively hazardous for any partially trained run that already has a `best.pt`.
- **Finding [SR-10 | P3]: Silent empty filter in `--languages` / `--vocab-sizes`**
  - `scripts/run_scheduler.py:433-439` filters `train_runs` and `eval_runs` by `args.languages` and `args.vocab_sizes` without checking that the resulting lists are non-empty or that the requested values exist in the manifest. A typo (e.g., `--languages hindi` or `--vocab-sizes 32000`) silently reports `0/0 complete` and exits `0`.

### 1.3 Pilot / Full Isolation
- **Verified:** `validate_experiment_isolation` (`scripts/run_scheduler.py:189-251`) enforces that `experiment_name`, `run_id`, `eval_id`, `train_run_id`, `checkpoint_dir`, `tokenizer_dir`, `data_dir`, `checkpoint_path`, `prediction_path`, and `metrics_path` reside under their respective base directories with the `cfg.name` prefix and do not reference the opposite experiment (`pilot` vs `full`).
- **Note:** `validate_experiment_isolation` is enforced in `run_scheduler.py:431`, though not in `run_experiment.py` when invoked standalone.

### 1.4 Duplicate-Run Prevention
- **Single-process:** Within a single `run_scheduler.py` invocation, `run_id` and `eval_id` are unique in the manifest and gated by `is_training_complete` / `is_eval_complete`.
- **Finding [SR-07 | P2]: No concurrency / PID lock**
  - Neither `run_scheduler.py` nor `run_experiment.py` acquires a file/PID lock per `run_id` or `eval_id`. Two concurrent scheduler invocations (or a manual `run_experiment.py` overlapping a scheduler) will both observe incomplete status and race on `last.pt`, `best.pt`, `train_log.jsonl`, `prediction_path`, and `metrics_path`.

---

## 2. Atomic Completion Markers & Crash Recovery

### 2.1 `is_training_complete` & Checkpoint Integrity
- **Finding [SR-03 | P1]: `is_training_complete` does not validate `last.pt` or `best.pt` contents**
  - `scripts/run_scheduler.py:114-137` checks only `ckpt.exists() and ckpt.stat().st_size > 0` for `last.pt` and `best.pt`, and checks `last_step >= max_steps` from `train_log.jsonl` (`_read_train_log_stats`).
  - **Failure mode 1 (stale `last.pt`):** In `Trainer.train` (`src/training/trainer.py:463-489`), `train_log.jsonl` logs `step == max_steps` at line 463 *before* `_run_validation_step()` (line 487) and `save_checkpoint("last.pt")` (line 489). If the process crashes during final validation, `train_log.jsonl` has `step == max_steps`, while `last.pt` is still at an earlier `save_every_steps` step (or missing `max_steps` state). `is_training_complete` falsely returns `True`.
  - **Failure mode 2 (corrupt `last.pt` / `best.pt`):** If either `.pt` file is non-empty but truncated/corrupt, `is_training_complete` still returns `True`, and `run_evaluation` will subsequently crash when calling `torch.load`.
- **Finding [SR-05 | P1]: Ungraceful crash on corrupt/empty `last.pt` during resume**
  - `scripts/run_experiment.py:79-81` sets `resume_path = last_ckpt if last_ckpt.exists() else None`. If `last.pt` is 0 bytes or corrupt, `Trainer.resume_from_checkpoint` (`torch.load`) raises an unhandled exception instead of failing clearly or falling back.

### 2.2 `train_log.jsonl` Partial-Line Crash Recovery
- **Verified (partial protection):** `_read_train_log_stats` (`scripts/run_scheduler.py:31-67`) catches `json.JSONDecodeError` and returns `(0, False, None, False)` (`is_valid = False`). Thus `is_training_complete` returns `False`, and `get_run_progress` falls back to `ckpt_step` from `last.pt`.
- **Finding [SR-06 | P2]: `Trainer._append_log` permanently corrupts `train_log.jsonl` after a mid-line crash**
  - `src/training/trainer.py:291-293` opens `self.log_path` in `"a"` mode and writes `json.dumps(record) + "\n"` without sanitizing or terminating any trailing incomplete line from a prior crash.
  - Upon resume, the new JSON record is concatenated directly onto the truncated line, making the entire file permanently unparseable by `_read_train_log_stats`. Consequently, `is_training_complete` will return `False` **forever**, even after training finishes to `max_steps`.

### 2.3 `is_eval_complete` & Non-Atomic Exports in `evaluate.py`
- **Finding [SR-01 | P0]: Non-atomic file writes in `src/evaluation/evaluate.py`**
  - `export_predictions_jsonl` (`src/evaluation/evaluate.py:306-313`) and `export_metrics_json` (`src/evaluation/evaluate.py:316-322`) both open the final `output_path` directly with `open(path, "w", encoding="utf-8")`, unlike `Trainer.save_checkpoint` which uses `.tmp` + `os.replace`.
  - A crash, OOM kill, or keyboard interrupt during `export_predictions_jsonl` leaves a truncated/corrupt JSONL file at `prediction_path`; a crash during `export_metrics_json` leaves a truncated JSON file at `metrics_path`.
- **Finding [SR-04 | P1]: `is_eval_complete` does not validate `prediction_path` contents**
  - `scripts/run_scheduler.py:139-158` parses `metrics_path` and checks `bleu` and `chrfpp`, but only checks `prediction_path.exists() and prediction_path.stat().st_size > 0`.
  - If `prediction_path` was truncated mid-write (or corrupted) while `metrics_path` is valid, `is_eval_complete` falsely returns `True`.

### 2.4 `last.pt` vs `best.pt` Mid-Epoch Restoration
- **Verified (sound core design):**
  - `Trainer.save_checkpoint` (`src/training/trainer.py:295-315`) atomically saves `model`, `optimizer`, `scheduler`, `scaler`, `step`, `epoch`, `epoch_batch_idx`, `best_val_loss`, and `rng_state` (Python, NumPy, Torch CPU, CUDA).
  - `save_checkpoint("last.pt")` is only invoked when `self.global_step % tcfg.save_every_steps == 0`, which is immediately after an optimizer step and `optimizer.zero_grad(set_to_none=True)`—so `grad_accum_steps > 1` boundaries are clean and `accum_loss == 0.0` on resume.
  - `on_epoch_start(epoch)` in `scripts/run_experiment.py:53-62` uses an explicit deterministic seed (`seed + epoch * 1_000_003`), and `DynamicTokenBatcher` (`src/training/batching.py:75`) uses `random.Random(self.seed + self.epoch)`, so skipping `self._epoch_batch_idx` batches on resume reproduces the exact batch sequence.
  - `run_training` resumes from `last.pt` while `run_evaluation` loads `best.pt`, preserving the distinction between optimization state and best-validation checkpoint.
- **Finding [SR-09 | P3]: Redundant validation on already-complete `last.pt`**
  - In `Trainer.train` (`src/training/trainer.py:397, 486`), `last_eval_step` is initialized to `-1`. If `run_experiment.py --mode train` is invoked on a `last.pt` already at `global_step == max_steps`, the `while` loop is skipped, `last_eval_step != self.global_step` triggers a redundant `_run_validation_step()`, appends a duplicate `val` record to `train_log.jsonl`, and overwrites `last.pt`.

---

## 3. ETA Calculation Accuracy (`compute_scheduler_eta`)

- **Finding [SR-08 | P2]: Padded-budget vs non-pad-token unit mismatch (~43% overestimate)**
  - `load_measured_throughput` (`scripts/run_scheduler.py:304-319`) prioritizes `pilot_qualification.json` (`throughput.mean_tokens_per_sec = 5667.57`), which in `Trainer` (`src/training/trainer.py:422, 460`) is computed from `non_pad_tokens = tgt_out.ne(pad_id).sum()`.
  - `compute_scheduler_eta` calls `estimate_experiment_hours` (`src/utils/hardware.py:230-232`), which computes `tokens_per_run = max_steps * batch_tokens * grad_accum_steps`—a **padded token budget**, not non-pad target tokens.
  - In `artifacts/manifests/pilot_qualification.json`, `mean_steps_per_sec = 1.984` at `tokens_per_step = 4096` (`8126.5` budget-tokens/sec, vs `5667.6` non-pad tokens/sec, ~69.7% packing efficiency). Dividing padded budget by non-pad throughput yields `0.4015h` pure training per pilot run instead of the actual `2000 / 1.984 = 1008s = 0.2800h` (**+43.4% overestimate**).
  - Additionally, `load_measured_throughput` uses `pilot_qualification.json` (`batch_tokens=2048`, `vocab=8000`) even when scheduling `configs/full.yaml` (`batch_tokens=4096`, `vocab=8000/16000`), ignoring `gpu_benchmark.json`'s budget-matched throughput row when `pilot_qualification.json` is present.

---

## Recommended Wave B Remediation Priorities

1. **P0 (`SR-01`):** Make `export_predictions_jsonl` and `export_metrics_json` in `src/evaluation/evaluate.py` atomic via `.tmp` + `os.replace`.
2. **P1 (`SR-02`):** Gate `_run_pending_evals` on `is_training_complete(train_run_spec, cfg.training.max_steps)` (using `e["train_run_id"]`), not just `best.pt.exists()`.
3. **P1 (`SR-03`, `SR-04`, `SR-05`):**
   - Validate `last.pt` (`step >= max_steps` and loadable) and `best.pt` (loadable) in `is_training_complete` (and handle corrupt `last.pt` cleanly in `run_training`).
   - Validate `prediction_path` JSONL lines and count (`>= num_samples` or exact match) in `is_eval_complete`.
4. **P2 (`SR-06`, `SR-07`, `SR-08`):**
   - Trim/repair any trailing partial line in `train_log.jsonl` on `Trainer` initialization/resume before appending.
   - Add per-run/per-eval lockfiles (with PID check) to prevent concurrent duplicate execution.
   - Align `compute_scheduler_eta` / `estimate_experiment_hours` units (either log/use budget tokens/sec or apply measured packing ratio) and prefer config-matched throughput.
