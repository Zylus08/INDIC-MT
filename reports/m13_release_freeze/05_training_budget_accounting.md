# Forensic Audit 05: Training Budget & Computational Accounting

**Auditor:** Agent 3 — Training Budget and Computational Accounting Auditor  
**Scope:** Wave A Read-Only Forensic Audit (`configs/full.yaml`, `configs/pilot.yaml`, `src/training/batching.py`, `src/training/trainer.py`, `src/utils/hardware.py`, `scripts/run_experiment.py`, `scripts/benchmark_gpu.py`, `artifacts/manifests/training_benchmark.json`, `artifacts/manifests/runtime_projections.json`)  
**Status:** Read-only audit complete; no `src/` files modified.

---

## Executive Summary

The project's nominal training budget of **`163.84M` tokens per full model** (`20,000` steps × `4,096` `batch_tokens` × `2` `grad_accum_steps`) is a **nominal upper-bound padded `max(src, tgt)` capacity**, not actual non-pad source tokens, actual non-pad target tokens, or tokens contributing to loss. Empirically, `training_benchmark.json` shows that actual non-pad target tokens (`tgt_out.ne(pad_id).sum()`) represent only **24.51% to 48.86%** of that nominal capacity.

Crucially, `runtime_projections.json` and `estimate_experiment_hours()` in `src/utils/hardware.py` divide **nominal capacity tokens (`163,840,000`)** by **`tokens_per_sec` measured in non-pad target tokens/sec** (`12,046.46`–`17,973.47` tok/s), creating a **2.05×–4.08× unit-mismatch overestimation** of training GPU-hours (and inverting the relative speed ranking across languages). In addition, `Trainer` does not persist any cumulative token, sample, or wall-time accounting across `save_checkpoint` / `resume_from_checkpoint`, and `bpe_dropout` (`p=0.1`) systematically alters both tokens/step and sentences/step relative to `canonical` training under the shared `batch_tokens` + `max_batch_sentences` constraints.

---

## Summary of Findings

| ID | Severity | Finding | Primary Location |
|---|---|---|---|
| **F-01** | **P0** | Unit mismatch in `runtime_projections.json` & `estimate_experiment_hours`: divides nominal padded `max(src,tgt)` capacity (`163.84M`) by non-pad `tgt_out` `tokens_per_sec`, overestimating training hours by **2.05×–4.08×** and inverting language speed rankings. | `artifacts/manifests/runtime_projections.json`, `src/utils/hardware.py:195-269` |
| **F-02** | **P1** | `max_batch_sentences = 64` caps batch size before `batch_tokens = 4096` whenever `max(len(src), len(tgt)) < 64`, causing actual non-pad `tgt_out` tokens to be only **24.51%–48.86%** of nominal `163.84M` (`~40.2M–80.0M` actual target tokens). | `configs/full.yaml:42-44`, `src/training/batching.py:89-105`, `artifacts/manifests/training_benchmark.json` |
| **F-03** | **P1** | `Trainer` persists zero computational accounting state (`total_non_pad_tgt_tokens`, `total_non_pad_src_tokens`, `total_samples`, `total_microbatches`, `cumulative_wall_sec`) in `save_checkpoint` / `resume_from_checkpoint` or `train()` return dict. | `src/training/trainer.py:295-335, 490-498` |
| **F-04** | **P1** | Canonical vs. BPE-dropout (`p=0.1`) are not matched in actual tokens/step or sentences/step: BPE-dropout increases subword fertility, yielding **+19.6% more non-pad `tgt_out` tokens/step** in `training_benchmark.json` while processing fewer sentences/step when token-capped, and incurs `~106.8s/epoch` CPU re-encoding overhead (`~0.59h` over 20 epochs vs. `62.0s` assumed in `runtime_projections.json`). | `scripts/run_experiment.py:53-62`, `src/training/batching.py:89-98`, `artifacts/manifests/training_benchmark.json:79,108` |
| **F-05** | **P2** | `Trainer.train()` `window_start_time` includes validation, checkpoint saving, and epoch-start re-encoding/batching inside subsequent/first logging windows, distorting `tokens_per_sec` and `step_time_sec` in `train_log.jsonl`. | `src/training/trainer.py:395-478` |
| **F-06** | **P3** | Loss averaging across `grad_accum_steps` (and OOM `split_divisor`) weights microbatches equally regardless of non-pad `tgt_out` token count per microbatch, rather than exact token-weighted averaging. | `src/training/trainer.py:514-520` |

---

## Detailed Forensic Audit

### 1. Reconstruction of the Claimed `163.84M` Tokens per Full Model

From `configs/full.yaml` (lines 42–44, 51) and `src/utils/hardware.py` (`estimate_experiment_hours`, lines 230–231):
- `max_steps = 20,000` (optimizer updates)
- `batch_tokens = 4,096` (max padded `max(src, tgt)` tokens per microbatch)
- `grad_accum_steps = 2` (microbatches per optimizer step)
- `tokens_per_step = 4,096 * 2 = 8,192`
- `tokens_per_run = 20,000 * 8,192 = 163,840,000` (**`163.84M`**)

Similarly, for `configs/pilot.yaml` (lines 42–43, 51):
- `max_steps = 2,000`, `batch_tokens = 2,048`, `grad_accum_steps = 2`
- `tokens_per_step = 2,048 * 2 = 4,096`
- `tokens_per_run = 2,000 * 4,096 = 8,192,000` (**`8.192M`**), matching `runtime_projections.json` (`workload_assumptions.pilot.tokens_per_run = 8192000`).

**What `163.84M` actually is:** It is the **theoretical ceiling on padded `max(len(src), len(tgt))` tensor capacity** across `40,000` microbatches—assuming every single microbatch hits `4,096` tokens without hitting `max_batch_sentences = 64`, with zero padding, zero length asymmetry between `src` and `tgt`, and without the 1-token `tgt_out` shift (`tgt[1:]`).

---

### 2. Taxonomy of Computational Accounting Quantities

The codebase conflates several distinct quantities. Their exact definitions in `src/training/batching.py` and `src/training/trainer.py` are:

| Quantity | Exact Formula / Code Definition | Tracked in `Trainer`? |
|---|---|---|
| **Max configured microbatch capacity** | `cfg.training.batch_tokens` (`4096` full / `2048` pilot) | Config only |
| **Max configured sentences/microbatch** | `cfg.training.max_batch_sentences` (`64` full & pilot) | Config only |
| **Microbatch budgeted padded tokens** | `len(batch) * max_i min(max_seq_len, max(len(src_i), len(tgt_i)))` (`DynamicTokenBatcher._build_batches`, lines 48, 53, 93) | No |
| **Allocated tensor elements (`src`, `tgt_out`)** | `B * L_src` + `B * L_tgt` where `L_tgt = max_i (len(tgt_i) - 1)` (`collate_mt_batch`, lines 168–173) | No |
| **Actual non-pad source tokens** | `(~batch["src_pad_mask"]).sum()` (includes `<bos>`, `<eos>`) | **No** |
| **Actual non-pad target tokens (`tgt_out`)** | `batch["tgt_out"].ne(self.pad_id).sum()` (includes `<eos>`, excludes `<bos>` via `tgt[1:]`) | Yes, in `window_tokens` only (not persisted) |
| **Tokens contributing to loss** | Same as non-pad `tgt_out` (`CrossEntropyLoss(ignore_index=pad_id)`) | Same as above |
| **Padded tokens** | `(B * L_src - non_pad_src) + (B * L_tgt - non_pad_tgt)` | **No** |
| **Microbatches** | `DataLoader` iterations (`grad_accum_steps` per optimizer step; `40,000` total for `full.yaml`) | Local `micro_step` only (not persisted) |
| **Optimizer updates (`global_step`)** | `self.global_step` (`20,000` max for `full.yaml`) | Yes (`step` in `last.pt` & `train_log.jsonl`) |
| **Samples (sentence pairs) processed** | `sum(len(batch))` across microbatches | **No** |
| **Epochs** | `self.epoch` (increments when `loader` exhausts, line 483) | Yes (`epoch` in `last.pt` & `train_log.jsonl`) |

**Why actual non-pad `tgt_out` is much smaller than `163.84M`:**
1. **`max_batch_sentences = 64` bottleneck:** Whenever the longest sequence in a bucket has `max(len(src), len(tgt)) < 4096 / 64 = 64` tokens, `DynamicTokenBatcher` stops at 64 sentences (`fits_sentences = candidate_size <= 64`, line 96) with `64 * max_len < 4096` padded tokens.
2. **Source-vs-target asymmetry:** `DynamicTokenBatcher` uses `max(len(src), len(tgt))` (line 48). When `len(src) > len(tgt)` (e.g., English source vs. Tamil target in `bf16_ta_v16000_canonical`), the batch budget is consumed by `src` length while `tgt_out` has far fewer tokens.
3. **Padding & `<bos>` shift:** Within each bucketed batch, shorter sequences are padded to `L_tgt`, and `tgt_out = tgt[1:]` removes 1 token per sequence.

---

### 3. `Trainer` Accounting & Checkpoint Persistence Audit

1. **`window_tokens` & `tokens_per_sec`** (`src/training/trainer.py:415, 422, 450, 460`):
   - `non_pad_tokens = int(batch["tgt_out"].ne(self.pad_id).sum().item())`
   - `tokens_per_sec = round(float(window_tokens) / elapsed, 2)`
   - Thus, `Trainer` reports **actual non-pad target (`tgt_out`) tokens per wall-clock second**.
2. **`steps_per_sec`**:
   - `Trainer` does **not** log `steps_per_sec`; it logs `step_time_sec = round(elapsed / float(max(1, window_steps)), 6)` (line 459).
   - `training_benchmark.json` computes `steps_per_sec = max_steps / total_wall_sec`.
3. **Timing contamination in `window_start_time`** (`trainer.py:395, 467, 473, 477`):
   - `window_start_time = time.perf_counter()` is reset at line 467 *before* `_run_validation_step()` (line 473) and `save_checkpoint("last.pt")` (line 477). Thus, every window immediately following an eval/checkpoint step includes validation and checkpoint I/O time in `elapsed`.
   - Similarly, `on_epoch_start` (re-encoding 100k pairs for BPE-dropout) and `_make_loader` run inside the active `window_start_time` window at the start of every epoch.
4. **Checkpoint persistence** (`trainer.py:295-335`):
   - `save_checkpoint` saves `step`, `epoch`, `epoch_batch_idx`, `best_val_loss`, `rng_state`, `config`, `optimization_budget`, `run_metadata`.
   - **Missing from checkpoints and `train()` return dict:** cumulative `total_non_pad_tgt_tokens`, `total_non_pad_src_tokens`, `total_padded_tokens`, `total_samples_processed`, `total_microbatches` / `micro_step`, and `cumulative_train_wall_sec`.
   - On `resume_from_checkpoint`, `micro_step`, `accum_loss`, `window_loss`, `window_steps`, `window_tokens`, and `window_start_time` are all reset (lines 390–395). (Because `save_every_steps` only fires right after an optimizer step, `micro_step % grad_accum_steps == 0` at checkpoint time, so gradient accumulation alignment is preserved, though undocumented.)

---

### 4. `runtime_projections.json` vs. `training_benchmark.json` (P0 Unit Mismatch)

Empirical comparison from `artifacts/manifests/training_benchmark.json` (each run has `max_steps = 60` and `effective_tokens_per_step_budget = 8,192`, i.e., `491,520` nominal capacity tokens):

| Benchmark Run | Nominal Capacity (60 steps) | Actual `total_non_pad_tokens` (`tgt_out`) | Actual / Nominal | `total_wall_sec` | `tokens_per_sec` (non-pad `tgt_out`/s) | `steps_per_sec` | Implied 20k-step Train Wall Time (`20000 / steps_per_sec`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16_hi_v8000_canonical` | 491,520 | 200,798 | **40.85%** | 12.898 s | 15,568.63 | 4.6520 | **1.194 h** |
| `bf16_hi_v16000_bpe_dropout` | 491,520 | 240,137 | **48.86%** | 13.361 s | 17,973.47 | 4.4908 | **1.237 h** |
| `bf16_ta_v16000_canonical` | 491,520 | 120,485 | **24.51%** | 10.002 s | 12,046.46 | **5.9990** | **0.926 h** |
| `fp16_hi_v16000_canonical` (`full.yaml` cfg) | 491,520 | 192,345 | **39.13%** | 14.252 s | 13,495.54 | 4.2098 | **1.320 h** |
| `fp32_hi_v16000_canonical` | 491,520 | 192,345 | **39.13%** | 17.434 s | 11,032.63 | 3.4415 | **1.614 h** |

**Exact reconstruction of `runtime_projections.json`:**
- `expected.train_tokens_per_sec = 14,771.03` = mean of the 4 mixed-precision runs' non-pad `tgt_out` `tokens_per_sec` (`(15568.63 + 17973.47 + 12046.46 + 13495.54) / 4 = 14,771.025`).
- `full_scope_1.expected.per_train_run_hours = 3.4428 h` is computed as:
  `((163,840,000 / 14,771.03) + 62.0 + 300.0 + 22.0) * (1 + 0.08) / 3600 = 3.4428 h`.
- **Why this is invalid:**
  1. **2.05×–4.08× overestimation:** `163,840,000` is nominal padded `max(src, tgt)` capacity, whereas `14,771.03` is non-pad `tgt_out` tokens/sec. For `fp16_hi_v16000_canonical` (which uses `full.yaml`'s exact `batch_tokens=4096, grad_accum_steps=2, max_batch_sentences=64`), 20,000 steps at `4.2098 steps/sec` takes **`1.320 h`** of training (`~1.54 h` with `encode+val+ckpt+8%` overhead), **not `3.4428 h`** (`41.31 h` projected vs. `~18.5 h` actual for 12 runs).
  2. **Inverted language ranking:** `bf16_ta_v16000_canonical` is labeled the `"conservative"` (slowest) run at `12,046.46 tok/s` (`4.4673 h/run`), even though it has the **fastest** `steps_per_sec` (`5.9990 steps/s` → `0.926 h` pure training) because Tamil `tgt_out` sequences are shorter (`2,008` non-pad `tgt_out` tokens/step vs. `4,002` for `hi` BPE-dropout).
  3. **Same bug in `src/utils/hardware.py:estimate_experiment_hours()`:** Lines 230–232 divide `max_steps * batch_tokens * grad_accum_steps` by `measured_tokens_per_sec`.

---

### 5. Canonical vs. BPE-Dropout (`p=0.1`) Batching & Compute Asymmetry

Under `scripts/run_experiment.py` (`_encode_pairs`, `_on_epoch_start`) and `DynamicTokenBatcher`:
1. **Higher subword fertility → more tokens/step, fewer sentences/step:**
   - BPE-dropout (`p=0.1`) produces longer token sequences for the same sentences.
   - Because `DynamicTokenBatcher` enforces both `len(batch) * max_len <= 4096` and `len(batch) <= 64`, canonical runs hit the `64`-sentence cap with smaller padded token counts (`~92.5%–96.2%` of microbatches are sentence-capped, leaving `56–69%` of `batch_tokens` unused), while BPE-dropout runs expand in token count per 64-sentence batch and hit `4096` tokens more often on long-sequence buckets.
   - **Direct empirical measurement (`data/processed/full/{lang}/train.jsonl`, first 5,000 pairs, `v16000`, `full.yaml` batcher settings `batch_tokens=4096, max_batch_sentences=64, grad_accum_steps=2`):**
     - `hi v16000 canonical (p=0.0)`: `mean src_len=24.99`, `mean tgt_len=25.92`, `74/80` (`92.5%`) microbatches sentence-capped, `125.00 sents/step`, `tgt_out non-pad = 38.03%` of nominal capacity.
     - `hi v16000 bpe_dropout (p=0.1)`: `mean src_len=30.24` (`+21.0%`), `mean tgt_len=31.49` (`+21.5%`), `70/81` (`86.4%`) microbatches sentence-capped, `123.46 sents/step` (`-1.2%`), `tgt_out non-pad = 45.96%` of nominal capacity (**+20.9% more non-pad target tokens/step**).
     - `ta v16000 canonical (p=0.0)`: `mean src_len=17.32`, `mean tgt_len=17.39`, `76/79` (`96.2%`) microbatches sentence-capped, `126.58 sents/step`, `tgt_out non-pad = 25.32%` of nominal capacity.
     - `ta v16000 bpe_dropout (p=0.1)`: `mean src_len=20.78` (`+20.0%`), `mean tgt_len=20.15` (`+15.9%`), `75/80` (`93.8%`) microbatches sentence-capped, `125.00 sents/step` (`-1.2%`), `tgt_out non-pad = 29.21%` of nominal capacity (**+15.4% more non-pad target tokens/step**).
   - This also matches `training_benchmark.json`: `bf16_hi_v16000_bpe_dropout` processed **`240,137`** non-pad `tgt_out` tokens in 60 steps (`4,002.3/step`, `48.86%` of nominal) vs. **`200,798`** (`3,346.6/step`, `40.85%` of nominal) for `bf16_hi_v8000_canonical` (**+19.6% more non-pad target tokens/step**), and experienced higher OOM pressure (`oom_recovery_count = 5` vs. `0`).
   - Over a fixed `max_steps = 20,000`, `bpe_dropout` therefore processes **~15–21% more actual non-pad target tokens** than `canonical` (and slightly fewer sentence pairs / epochs).
2. **Epoch re-encoding overhead:**
   - `training_benchmark.json` records `encode_sec = 106.81 s` for `bpe_dropout` vs. `17.12–27.78 s` for `canonical`.
   - `run_experiment.py:_on_epoch_start` re-encodes all 100,000 pairs on every epoch. Over ~20 epochs, this adds `~2,136 s` (**`0.59 h/run`**) of CPU-bound encoding overhead—nearly **35× larger** than the `62.0 s` (`0.017 h`) assumed in `runtime_projections.json`. (In addition, at `epoch == 0`, `run_experiment.py:50` and `_on_epoch_start(0)` encode all 100,000 pairs twice.)

---

## Recommended Remediation (For Wave B)

1. **P0 — Fix `estimate_experiment_hours()` & regenerate `runtime_projections.json`:**
   - Project training time using **`steps_per_sec`** (`max_steps / steps_per_sec`) or consistent units (e.g., actual `non_pad_tgt_tokens_per_step * max_steps / non_pad_tgt_tokens_per_sec`), never `nominal_capacity_tokens / non_pad_tokens_per_sec`.
   - Include per-epoch `encode_sec` (`~107s * num_epochs`) for `bpe_dropout` runs in `runtime_projections.json`.
2. **P1 — Add exact cumulative accounting to `Trainer` & checkpoints:**
   - Track and persist in `save_checkpoint` / `resume_from_checkpoint` and `Trainer.train()` return dict: `total_non_pad_tgt_tokens`, `total_non_pad_src_tokens`, `total_padded_tokens`, `total_samples_processed`, `total_microbatches`, and `cumulative_train_wall_sec`.
   - Log `steps_per_sec` and `samples_per_sec` alongside `tokens_per_sec` in `train_log.jsonl`.
3. **P2 — Isolate `window_start_time` in `Trainer.train()`:**
   - Exclude `_run_validation_step()`, `save_checkpoint()`, and `on_epoch_start()` / `_make_loader()` from the step-throughput `window_start_time` timer so `tokens_per_sec` and `step_time_sec` measure pure training step throughput.
4. **P2 — Document the Canonical vs. BPE-Dropout matched-optimizer-step budget:**
   - Explicitly report both `optimizer_steps` (`20,000`, matched) and `actual_non_pad_tgt_tokens` / `samples_processed` (which differ by design due to BPE-dropout fertility under fixed `batch_tokens` + `max_batch_sentences`), rather than claiming `163.84M` tokens per model.
