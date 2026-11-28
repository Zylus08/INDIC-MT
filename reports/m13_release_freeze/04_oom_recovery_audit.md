# Forensic Audit Report: OOM Recovery & Optimizer Integrity (`src/training/trainer.py`)

- **Audit ID**: M13-WaveA-Agent2
- **Target**: `E:\INDIC-MT\src\training\trainer.py`
- **Scope**: `_is_cuda_oom`, `_split_batch`, `_try_microbatch`, `_run_microbatch_with_oom_recovery`, and `Trainer.train()`
- **Mode**: Read-only forensic audit (no `src/` files modified)

---

## Executive Summary

A line-by-line forensic audit of `E:\INDIC-MT\src\training\trainer.py` identified **two P0 (critical) bugs**, **three P1 (high) bugs**, and **two P2 (medium) bugs** in the CUDA OOM recovery, gradient accumulation, loss normalization, and AMP optimizer-step logic:

| ID | Severity | Title | Location |
|---|---|---|---|
| **OOM-01** | **P0** | Partial / duplicate gradient accumulation on mid-backward OOM | `trainer.py:417-421, 518-520, 559-587` |
| **OOM-02** | **P0** | Incorrect gradient normalization & loss weighting when splitting uneven-token batches | `trainer.py:220-223, 514-520` |
| **OOM-03** | **P1** | Unexpected RNG-state advancement (dropout) across OOM retries | `trainer.py:508-520, 540-588` |
| **OOM-04** | **P1** | Uncaught OOM before forward (`_move_batch`) and before optimizer update (`scaler.step`) | `trainer.py:414, 428-438` |
| **OOM-05** | **P1** | `scheduler.step()` and `global_step` advance when `GradScaler` skips `optimizer.step()` | `trainer.py:435-440` |
| **OOM-06** | **P2** | Premature `_epoch_batch_idx` increment before microbatch completion | `trainer.py:413-421` |
| **OOM-07** | **P2** | Mid-accumulation epoch boundary carries partial gradients across epochs | `trainer.py:425-484` |

---

## Detailed Findings

### [P0] OOM-01: Partial / Duplicate Gradient Accumulation on Mid-Backward OOM

- **Locations**:
  - `Trainer.train()` (`src/training/trainer.py:417-421`)
  - `Trainer._try_microbatch()` (`src/training/trainer.py:518-520`)
  - `Trainer._run_microbatch_with_oom_recovery()` (`src/training/trainer.py:536-587`)

- **Root Cause**:
  `scaled_loss.backward()` mutates `param.grad` in-place layer-by-layer as the autograd graph is traversed in reverse. When a CUDA OOM occurs **mid-backward**, parameters whose `.backward()` already executed retain partial gradients in `param.grad`. `_run_microbatch_with_oom_recovery` only calls `self.optimizer.zero_grad(set_to_none=True)` when `allow_zero_grad` is `True` (line 559). However, `allow_zero_grad` is `False` in two common scenarios:
  1. **Second half of any OOM split** (line 585): `pending.append((second_half, next_divisor, False))`. After `first_half` succeeds and writes `grad(first_half) / 2` into `param.grad`, if `second_half` OOMs mid-backward, `allow_zero_grad` is `False` so `second_half`'s partial gradients are **not** cleared. When `second_half` is split into `(second_half_a, second_half_b)` with `split_divisor=4` and retried, the layers that ran before the OOM accumulate:
     $$\text{grad}(\text{first\_half})/2 + \underbrace{\text{grad}(\text{second\_half})/2}_{\text{leaked from failed backward}} + \text{grad}(\text{second\_half\_a})/4 + \text{grad}(\text{second\_half\_b})/4$$
     resulting in **2x duplicated gradients** on late layers (e.g., decoder/output projection) and asymmetric gradients across the network.
  2. **Gradient accumulation (`grad_accum_steps > 1`)** (line 420): `can_zero_grad=(micro_step % tcfg.grad_accum_steps == 0)`. For every micro-step `1 .. grad_accum_steps - 1`, `can_zero_grad` is `False` for the entire micro-batch (including `first_half`). Any mid-backward OOM corrupts and duplicates gradients for that micro-step.

- **Minimal Reproduction**:
  1. Configure `grad_accum_steps=1`, `batch_size=4`.
  2. Trigger CUDA OOM during `backward()` of `second_half` (after `first_half` succeeds and after at least one parameter's `.grad` is populated in `second_half`'s backward pass).
  3. Inspect `param.grad` after `_run_microbatch_with_oom_recovery` returns: late-layer gradients equal `grad(first_half)/2 + 2 * grad(second_half)/2`, whereas early-layer gradients equal `grad(first_half)/2 + grad(second_half)/2`.

- **Recommended Remediation**:
  - Before executing `_try_microbatch` when `allow_zero_grad` is `False` (i.e., `param.grad` already holds valid accumulated gradients), snapshot existing `param.grad` tensors to CPU (or a staged accumulator) if and only if needed for rollback, OR accumulate into a separate gradient buffer and only add into `param.grad` after a sub-batch's backward completes.
  - Specifically, for a model of this size (`d_model=256`, ~10M params), snapshotting existing `param.grad` to CPU before `_try_microbatch` when `not allow_zero_grad` uses **zero extra GPU memory** and allows `self.optimizer.zero_grad(set_to_none=True)` + exact restoration of prior gradients on mid-backward OOM.

---

### [P0] OOM-02: Incorrect Gradient Normalization & Loss Weighting on Split Batches with Uneven Token Counts

- **Locations**:
  - `Trainer.__init__()` (`src/training/trainer.py:220-223`)
  - `Trainer._try_microbatch()` (`src/training/trainer.py:514-520`)
  - `Trainer._run_microbatch_with_oom_recovery()` (`src/training/trainer.py:529-534`)

- **Root Cause**:
  `self.criterion` is `nn.CrossEntropyLoss(ignore_index=self.pad_id, label_smoothing=...)`, which defaults to `reduction="mean"` (averaging over non-pad target tokens in the sub-batch). `_try_microbatch` scales the loss by `1 / (grad_accum_steps * split_divisor)` (line 518), which assumes every split half contains an identical number of non-pad target tokens.
  Although `DynamicTokenBatcher` buckets by `max(len(src), len(tgt))`, `src` and `tgt` lengths can differ by up to `max_length_ratio = 3.0`, so two halves of a batch frequently have unequal non-pad target token counts $N_1 \neq N_2$.
  For $B = B_1 \cup B_2$ with token counts $N_1 = 10, N_2 = 40$ and loss sums $S_1, S_2$:
  - Exact unsplit loss: $\frac{S_1 + S_2}{50}$
  - Split loss computed by `_try_microbatch`: $\frac{1}{2}\left(\frac{S_1}{10} + \frac{S_2}{40}\right) = \frac{4 S_1 + S_2}{80} \neq \frac{S_1 + S_2}{50}$
  Tokens in $B_1$ are over-weighted by $2.5\times$ and tokens in $B_2$ are under-weighted by $0.625\times$, violating the docstring guarantee at lines 531–532. Additionally, if a sub-batch has 0 non-pad target tokens, `reduction="mean"` produces `NaN`.

- **Minimal Reproduction**:
  1. Construct a batch of 2 sequences with `tgt_out` non-pad counts `[10, 40]`.
  2. Run `_run_microbatch_with_oom_recovery` with an injected OOM on the full batch so it splits into `[10]` and `[40]`.
  3. Compare returned loss and parameter gradients against a non-OOM run on the same batch: both differ significantly.

- **Recommended Remediation**:
  - Compute `total_non_pad = int(batch["tgt_out"].ne(self.pad_id).sum().item())` once at the start of `_run_microbatch_with_oom_recovery`.
  - Use `reduction="sum"` (or multiply `mean` by `sub_non_pad / total_non_pad`) and scale by `1.0 / (grad_accum_steps * max(1, total_non_pad))`.

---

### [P1] OOM-03: Unexpected RNG-State Advancement on OOM Retry

- **Location**: `Trainer._try_microbatch()` (`src/training/trainer.py:508-520`), `Trainer._run_microbatch_with_oom_recovery()` (`src/training/trainer.py:540-588`)
- **Root Cause**:
  `self.model` is in `train()` mode (`line 384`), so `_call_model(batch)` applies dropout layers that advance PyTorch's CPU/CUDA RNG state during forward propagation. If CUDA OOM occurs late in forward (e.g., output projection) or during `backward()`, the RNG state has already advanced. Retrying `first_half` and `second_half` without restoring RNG state permanently shifts the RNG stream, breaking bit-exact determinism between OOM and non-OOM runs.
- **Recommended Remediation**:
  Capture `torch` / `cuda` RNG state before `_try_microbatch` and restore it in the OOM recovery path before retrying split halves.

---

### [P1] OOM-04: Uncaught OOM Before Forward (`_move_batch`) and Before Optimizer Update (`scaler.step`)

- **Locations**:
  - `Trainer.train()` line 414: `batch = self._move_batch(raw_batch)`
  - `Trainer.train()` lines 428–436: `self.scaler.unscale_()`, `clip_grad_norm_()`, `self.scaler.step(self.optimizer)`
- **Root Cause**:
  1. **Before forward**: `_move_batch(raw_batch)` allocates GPU tensors for the full micro-batch *outside* `_run_microbatch_with_oom_recovery`. An OOM during H2D transfer crashes training instead of splitting the CPU batch before moving sub-batches to GPU.
  2. **Before optimizer update**: `clip_grad_norm_` and `scaler.step(self.optimizer)` (which lazily allocates AdamW `exp_avg` / `exp_avg_sq` state tensors on step 1) are not guarded. If `scaler.unscale_()` succeeds and `scaler.step()` OOMs, `GradScaler` remains in `OptState.UNSCALED` if caught externally. (Note: `scheduler.step()` and `global_step` are *not* advanced on an unhandled exception here, so no duplicate optimizer/scheduler update occurs.)
- **Recommended Remediation**:
  Move sub-batches to `self.device` inside `_run_microbatch_with_oom_recovery` (or catch OOM in `_move_batch` and split on CPU first).

---

### [P1] OOM-05: `scheduler.step()` and `global_step` Advance When `GradScaler` Skips `optimizer.step()`

- **Location**: `Trainer.train()` (`src/training/trainer.py:435-440`)
- **Root Cause**:
  ```python
  self.scaler.step(self.optimizer)
  self.scaler.update()
  self.optimizer.zero_grad(set_to_none=True)
  self.scheduler.step()
  self.global_step += 1
  ```
  When `mixed_precision == "fp16"` and `GradScaler` detects `inf`/`nan` gradients during `unscale_()`, `self.scaler.step(self.optimizer)` **skips** `optimizer.step()` and `scaler.update()` reduces the scale factor. However, `self.scheduler.step()` and `self.global_step += 1` still execute unconditionally, advancing the LR schedule without an optimizer update (and triggering PyTorch's `lr_scheduler.step() before optimizer.step()` warning).
- **Recommended Remediation**:
  Record `scale_before = self.scaler.get_scale()` before `scaler.step()` / `scaler.update()`. Only call `self.scheduler.step()` when `not self.scaler.is_enabled() or self.scaler.get_scale() >= scale_before` (i.e., when `optimizer.step()` was not skipped).

---

### [P2] OOM-06: Premature `_epoch_batch_idx` Increment Before Microbatch Completion

- **Location**: `Trainer.train()` (`src/training/trainer.py:413-421`)
- **Root Cause**:
  `self._epoch_batch_idx = batch_idx + 1` is updated at line 413 *before* `_run_microbatch_with_oom_recovery(batch, ...)` at line 417. In normal execution `save_checkpoint` is only called after `global_step` increments, so `last.pt` is consistent; however, if an external wrapper catches an OOM/exception and calls `save_checkpoint()`, the failed batch would be silently skipped on resume.
- **Recommended Remediation**:
  Move `self._epoch_batch_idx = batch_idx + 1` to after `_run_microbatch_with_oom_recovery` succeeds (or after `global_step += 1` at accumulation boundaries).

---

### [P2] OOM-07: Mid-Accumulation Epoch Boundary Carries Partial Gradients Across Epochs

- **Location**: `Trainer.train()` (`src/training/trainer.py:425-484`)
- **Root Cause**:
  If `len(loader)` is not divisible by `grad_accum_steps`, the epoch loop exits with `micro_step % grad_accum_steps != 0`. `param.grad`, `micro_step`, and `accum_loss` carry over into `epoch + 1`, so the first optimizer step of the new epoch mixes gradients from two epochs (and `step_loss` averages across them).
- **Recommended Remediation**:
  Document this behavior explicitly or flush/drop incomplete accumulation windows consistently at epoch boundaries if strict per-epoch isolation is desired.

---

## Summary of Verified Invariants

| Invariant | Status | Notes |
|---|---|---|
| No partially accumulated / duplicate gradients on OOM | **FAIL (P0)** | `OOM-01`: Mid-backward OOM with `allow_zero_grad=False` duplicates partial `.grad`. |
| No silent sample skipping | **PASS (normal) / WARN (P2)** | `_split_batch` covers all indices (`[:mid]` + `[mid:]`); `OOM-06` only affects external crash-save. |
| No duplicate optimizer update or LR scheduler advance without optimizer step | **PASS (OOM) / FAIL (AMP `inf`/`nan`, P1)** | OOM before `scaler.step` does not advance scheduler; `OOM-05` advances scheduler on `GradScaler` `inf`/`nan` skip. |
| Exact gradient normalization on split batches | **FAIL (P0)** | `OOM-02`: `CrossEntropyLoss(reduction='mean')` + `1/split_divisor` misweights uneven token-count splits. |
| Uncorrupted AMP `GradScaler` state | **PASS (microbatch OOM) / WARN (P1)** | Microbatch OOM does not touch `GradScaler` state; `OOM-04` leaves `UNSCALED` if `scaler.step` itself OOMs. |
| Accurate token-budget accounting & RNG preservation | **PASS (tokens) / FAIL (RNG, P1)** | `window_tokens` is accurate; `OOM-03` advances dropout RNG on failed forward passes. |
