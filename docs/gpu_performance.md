# GPU Performance Engineering Guide

This guide documents hardware discovery, memory/precision tradeoffs, throughput optimization, and resumable execution procedures for **INDIC-MT** (`Seq2SeqTransformer` training and evaluation).

> [!NOTE]
> **Measured Hardware Qualification (2026-11-27)**: All local GPU figures below are exact measurements recorded on **NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MB VRAM, Ampere `sm_86`, Driver `592.82`, PyTorch `2.5.1+cu121`, CUDA `12.1`, cuDNN `90100`)** via `scripts/benchmark_gpu.py` and stored in `artifacts/manifests/gpu_benchmark.json`. Cloud GPU rows remain unmeasured until benchmarked on target cloud hardware.

---

## 1. Hardware Discovery & Runtime Estimation

Use `src/utils/hardware.py` to inspect host capabilities and estimate total experiment GPU-hours from empirical throughput:

```bash
python -c "import json; from src.utils.hardware import discover_hardware; print(json.dumps(discover_hardware(), indent=2))"
```

### What `discover_hardware()` Reports
- **Platform & CPU**: OS, Python version, logical and physical CPU cores.
- **RAM & Disk**: Total/available system memory (`psutil`) and free disk space on the workspace volume.
- **NVIDIA Driver / GPU (`nvidia-smi`)**: Queries `nvidia-smi` (if present) for GPU name, VRAM (MB/GB), driver version, and compute capability.
- **PyTorch & CUDA**: `torch.__version__`, `torch.cuda.is_available()`, CUDA/cuDNN versions, per-device VRAM, `fp16` support, and `bf16` support (`torch.cuda.is_bf16_supported()`).

### Benchmarking on Target Hardware

Run the benchmark suite before launching full-scale training:

```bash
python scripts/benchmark_gpu.py --config configs/full.yaml
```

This benchmarks `Seq2SeqTransformer` forward + backward + `AdamW` steps across:
- **Precision modes**: `fp32`, `fp16` (with `GradScaler`), and `bf16` (skipped automatically if unsupported).
- **Batch token budgets**: `1024`, `2048`, `4096` (with `OOM` caught cleanly and recorded per configuration).
- **Checkpoint overhead**: Atomic `torch.save` + `torch.load` latency and artifact size.
- **CPU fallback**: If CUDA is unavailable (e.g., CPU-only PyTorch build), the script safely falls back to CPU (`fp32` only) and records `"fallback_to_cpu": true` in `artifacts/manifests/gpu_benchmark.json`.

Once `tokens_per_sec` is measured on the target GPU, `estimate_experiment_hours(measured_tokens_per_sec, cfg, num_train_runs=12)` computes per-run and total hours using:

$$\text{tokens\_per\_run} = \text{max\_steps} \times \text{batch\_tokens} \times \text{grad\_accum\_steps}$$

plus periodic validation and checkpointing overhead.

### Measured Benchmark Results (RTX 3050 Laptop GPU, 4 GB VRAM)

Command executed (`configs/full.yaml`, `vocab_size=16000`, `seq_len=64`, `warmup_steps=3`, `measure_steps=10`, `seed=42`):

```bash
.\.venv-cuda\Scripts\python.exe scripts/benchmark_gpu.py --config configs/full.yaml --token-budgets 1024 2048 4096 6144 8192 --measure-steps 10 --warmup-steps 3
```

| Precision | Token Budget | Batch Size | Mean Step (ms) | Tokens/sec | Peak Allocated (MB) | Peak Reserved (MB) | Est. Per-Run (hrs) | Est. 12-Run Total (hrs) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `fp32` | `1024` | `16` | `227.075` | `4,509.53` | `521.32` | `576.00` | `10.6863` | `128.2351` | `ok` |
| `fp32` | `2048` | `32` | `238.806` | `8,576.00` | `918.84` | `1,056.00` | `5.6616` | `67.9390` | `ok` |
| `fp32` | `4096` | `64` | `195.328` | `20,969.90` | `1,699.13` | `1,970.00` | `2.3683` | `28.4192` | `ok` |
| `fp32` | `6144` | `96` | `314.067` | `19,562.68` | `2,493.92` | `2,910.00` | `2.5322` | `30.3863` | `ok` |
| `fp32` | `8192` | `128` | `347.736` | `23,558.13` | `3,270.72` | `3,836.00` | `2.1179` | `25.4148` | `ok` |
| `fp16` | `1024` | `16` | `242.034` | `4,230.82` | `452.95` | `516.00` | `11.3843` | `136.6122` | `ok` |
| `fp16` | `2048` | `32` | `239.960` | `8,534.75` | `760.55` | `876.00` | `5.6885` | `68.2622` | `ok` |
| `fp16` | `4096` | `64` | `218.081` | `18,781.98` | `1,365.24` | `1,634.00` | `2.6337` | `31.6047` | `ok` |
| `fp16` | `6144` | `96` | `402.851` | `15,251.28` | `1,978.37` | `2,394.00` | `3.2227` | `38.6728` | `ok` |
| `fp16` | `8192` | `128` | `219.910` | `37,251.57` | `2,578.62` | `3,120.00` | `1.3723` | `16.4670` | `ok` |
| `bf16` | `1024` | `16` | `241.479` | `4,240.53` | `452.95` | `516.00` | `11.3585` | `136.3016` | `ok` |
| `bf16` | `2048` | `32` | `206.780` | `9,904.24` | `760.55` | `876.00` | `4.9143` | `58.9718` | `ok` |
| `bf16` | `4096` | `64` | `202.957` | `20,181.63` | `1,365.24` | `1,634.00` | `2.4573` | `29.4873` | `ok` |
| `bf16` | `6144` | `96` | `196.043` | `31,340.04` | `1,978.37` | `2,394.00` | `1.6142` | `19.3707` | `ok` |
| `bf16` | `8192` | `128` | `195.564` | `41,889.19` | `2,578.62` | `3,120.00` | `1.2302` | `14.7628` | `ok` |

- **Checkpoint Overhead (`vocab_size=16000`, 3 trials)**: `36.89 MB` per checkpoint, `0.2184 s` mean atomic save, `0.2091 s` mean load.
- **OOM Boundary Verification (`seq_len=64`)**: Probing higher budgets (`10240`, `12288`, `16384`) confirmed clean `status="oom"` handling in `scripts/benchmark_gpu.py`:
  - **`fp32`**: OOMs at `token_budget=10240` (`batch_size=160`, tried to allocate `626.00 MiB` on top of `3.35 GiB` allocated). Safe ceiling is `8192` (`3,270.72 MB` allocated / `3,836.00 MB` reserved).
  - **`fp16` / `bf16`**: Succeeds at `token_budget=10240` (`3,196.07 MB` allocated / `3,874.00 MB` reserved for `fp16` at `43,628.26 tok/s`; `3,196.06 MB` allocated / `3,876.00 MB` reserved for `bf16` at `42,856.33 tok/s`) and OOMs at `token_budget=12288` (`batch_size=192`, tried to allocate `750.00 MiB`).

### Authentic-Data Training Benchmark (60 Steps + FLORES `dev` + Checkpoint Save)

Measured end-to-end on `data/processed/full/{lang}/train.jsonl` (`100,000` pairs) with 1 FLORES `dev` validation check (`997` pairs) at step 60 and atomic `last.pt` checkpoint save (`artifacts/manifests/training_benchmark.json`):

| Config / Run | Precision | `batch_tokens` × `grad_accum` (`max_sent`) | End-to-End `tok/s` | Train-Only `tok/s` | `steps/s` | Peak Alloc (MB) | Peak Reserved (MB) | Optim State (MB) | OOM Recoveries | `val_loss` (Step 60) | Finite Losses |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `hi` `v8000` `canonical` | `bf16` | `8192 × 1` (`128`) | `15,568.63` | `17,720.70` | `4.6520` | `1,679.07` | `2,504.00` | `57.82` | `0` | `8.540785` | `true` |
| `hi` `v16000` `bpe_dropout` | `bf16` | `8192 × 1` (`128`) | `17,973.47` | `20,277.97` | `4.4908` | `2,555.87` | `2,704.00` | `73.45` | `5` | `9.297708` | `true` |
| `ta` `v16000` `canonical` | `bf16` | `8192 × 1` (`128`) | `12,046.46` | `16,106.48` | `5.9990` | `2,554.32` | `2,606.00` | `73.45` | `1` | `9.634266` | `true` |
| `hi` `v16000` `canonical` | `fp16` | `4096 × 2` (`64`) | `13,495.54` | `16,231.18` | `4.2098` | `1,392.06` | `1,662.00` | `73.45` | `0` | `9.184905` | `true` |
| `hi` `v16000` `canonical` | `fp32` | `4096 × 2` (`64`) | `11,032.63` | `13,627.79` | `3.4415` | `1,727.26` | `2,008.00` | `73.45` | `0` | `9.184907` | `true` |

Key findings on authentic Samanantar + FLORES `dev` data:
- **`fp16@4096×2` vs. `fp32@4096×2` (`hi` `v16000` `canonical`)**: `fp16` is **1.22x faster** end-to-end (`13,495.54` vs. `11,032.63 tok/s`), uses **335.20 MB less peak allocated VRAM** (`1,392.06` vs. `1,727.26 MB`), has zero OOM recoveries, and matches `fp32` validation loss (`9.184905` vs. `9.184907`).
- **`bf16@8192×1` on `v16000`**: Achieves higher peak throughput (`17,973.47 tok/s` end-to-end on `hi` `v16000` `bpe_dropout`, **1.33x faster** than `fp16@4096×2`), but dynamic-length batches with `v16000` output logits approach the 4 GB VRAM ceiling (`2,555.87 MB` allocated / `2,704.00 MB` reserved) and trigger `Trainer` OOM recovery (`5` splits on `hi` `bpe_dropout`, `1` split on `ta` `canonical`).
- **Controlled OOM Recovery (`Trainer._run_microbatch_with_oom_recovery`)**: When a micro-batch of size `B > 1` hits `torch.cuda.OutOfMemoryError`, `Trainer` releases failed autograd/traceback references, clears the CUDA cache, logs an `oom_recovery` event + `RuntimeWarning`, splits the micro-batch into `(B // 2, B - B // 2)`, and scales each sub-batch's loss by `1 / (grad_accum_steps * split_divisor)` to preserve the exact effective gradient and token budget per optimizer step (re-raising if `B <= 1`).

---

## 2. Safe Batch Sizes, Token Budgets & Compute Feasibility Gate

The default `Seq2SeqTransformer` (`d_model=256`, `nhead=4`, `3+3` layers, `dim_feedforward=1024`, `max_seq_len=128`, shared vocab `8000` or `16000`) is compact, but activation memory scales quadratically with sequence length in self/cross-attention and linearly with `batch_size * seq_len * vocab_size` in the output projection and cross-entropy loss.

### Recommended Starting Profiles (Matched 8,192 Effective Tokens/Step)

| Hardware Tier | Typical VRAM | `batch_tokens` | `max_batch_sentences` | `grad_accum_steps` | Effective Tokens / Step | `mixed_precision` | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **4 GB Laptop GPU (Safe Default)** | 4 GB | `4096` | `64` | `2` | `8192` | `fp16` | `1,365.24 MB` alloc / `1,634.00 MB` reserved; ~2.4 GB headroom for `seq_len=128` & Windows WDDM |
| **4 GB Laptop GPU (High-Throughput)** | 4 GB | `8192` | `128` | `1` | `8192` | `fp16` (or `bf16`) | `2,578.62 MB` alloc / `3,120.00 MB` reserved; 1.98x faster (`37,251.57 tok/s`), tighter VRAM margin |
| **Mid-Range Cloud GPU** (e.g., T4) | 16 GB | `4096`–`8192` | `64`–`128` | `1`–`2` | `8192` | `fp16` | Plenty of VRAM headroom; `bf16` unavailable on Turing T4 |
| **Modern Cloud GPU** (e.g., L4, A10G, A100) | 24–80 GB | `8192` | `128` | `1` | `8192` | `bf16` (or `fp16`) | Eliminates gradient-accumulation overhead and supports parallel runs |

> [!TIP]
> **Preserving Optimization Budget**: Across all experimental conditions (A–D), keep the effective tokens per optimizer step (`batch_tokens * grad_accum_steps = 8192` in `configs/full.yaml`) and `max_steps = 20000` identical (`163.84M` tokens/run). Switching between `batch_tokens=4096, grad_accum_steps=2` and `batch_tokens=8192, grad_accum_steps=1` preserves `verify_matched_optimization_budget()`.

### Compute Feasibility Gate (RTX 3050 Laptop GPU vs. Weekend Deadline)

Projections computed via `estimate_experiment_hours()` using measured RTX 3050 `fp16` throughput (`18,781.98 tok/s` at default `batch_tokens=4096`, and `37,251.57 tok/s` at `batch_tokens=8192`), assuming 20 validation events (`15 s` each), 11 checkpoint saves (`2 s` each), and `5%` misc overhead for `full.yaml` (`163.84M` tokens/run):

| Scope | Matrix | Runs | `pilot.yaml` (`fp16@4096`, 8.19M tok/run) | `full.yaml` Default (`fp16@4096`, `18,781.98 tok/s`) | `full.yaml` Tuned (`fp16@8192`, `37,251.57 tok/s`) | Local RTX 3050 Verdict (48h Weekend Gate) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Scope 1** | 1 lang × 1 vocab (A/C + B/D) | **2** | `0.33 h` (`0.1633 h/run`) | **`5.27 h`** (`2.6337 h/run`) | **`2.74 h`** (`1.3723 h/run`) | **PASS (Feasible locally)** — completes in a single session |
| **Scope 2** | 3 langs × 1 vocab | **6** | `0.98 h` (`0.1633 h/run`) | **`15.80 h`** (`2.6337 h/run`) | **`8.23 h`** (`1.3723 h/run`) | **PASS WITH CAUTION** — feasible over a weekend using `last.pt` resume |
| **Scope 3** | 3 langs × 2 vocabs (complete) | **12** | `1.96 h` (`0.1633 h/run`) | **`31.60 h`** (`2.6337 h/run`) | **`16.47 h`** (`1.3723 h/run`) | **REMOTE GPU RECOMMENDED** — 31.60 h default (plus 24× beam-search evals) risks laptop thermal throttling and weekend overrun |

**Remote GPU Guidance for Scope 3 (`12` full training runs + `24` beam-search evaluations)**:
- Use a **cloud GPU with >=16 GB VRAM** (e.g., **NVIDIA T4 16 GB**, **L4 24 GB**, or **A100 40/80 GB**) with `batch_tokens=8192, grad_accum_steps=1, max_batch_sentences=128` (`bf16` on L4/A100, `fp16` on T4).
- On a laptop RTX 3050 (4 GB), Scope 1 and `pilot.yaml` (full 12-run pilot in `1.96 h`) are ideal for local iteration and ablation verification before dispatching Scope 3 to cloud compute.

---

## 3. Precision Mode Tradeoffs

| Mode | Numerical Range | Hardware Requirement | Pros | Cons / Risks |
| :--- | :--- | :--- | :--- | :--- |
| **`fp32`** | 8-bit exp, 23-bit mantissa | Any CPU/GPU | Maximum numerical stability; no scaler needed | Highest VRAM usage; slowest throughput on Tensor Core GPUs |
| **`fp16`** | 5-bit exp, 10-bit mantissa | CUDA GPUs (Volta/Turing/Ampere+) | ~1.5–2x lower activation/weight memory; Tensor Core speedup | Narrow exponent range requires `torch.amp.GradScaler` (handled automatically in `Trainer`) |
| **`bf16`** | 8-bit exp, 7-bit mantissa | Ampere (`sm_80` / `sm_86`) or newer | Same dynamic range as `fp32` (no `GradScaler` needed); Tensor Core speedup | Slightly lower mantissa precision; unavailable on older Turing/Pascal GPUs |

In `src/training/trainer.py`, `Trainer` enables `torch.amp.autocast` only when `device.type == "cuda"` and activates `GradScaler("cuda", enabled=...)` specifically for `fp16`.

---

## 4. DataLoader & Training Throughput Tips

1. **Dynamic Token Batching (`DynamicTokenBatcher`)**:
   - Batches are formed up to `batch_tokens` and `max_batch_sentences`, grouping similar-length sequences to minimize `<pad>` waste.
   - Keep `max_seq_len` (`128` in `configs/full.yaml`) tight; memory in attention and logits scales with actual padded batch length.
2. **Host-to-Device Transfers**:
   - `Trainer._move_batch` uses `tensor.to(self.device, non_blocking=True)`.
   - On Linux cloud instances with multi-core CPUs, increasing `num_workers` (`2`–`4`) and enabling `pin_memory=True` can overlap tokenization/collation with GPU compute.
   - On Windows, `Trainer._make_loader` defaults to `num_workers=0` to avoid spawn overhead and pickling issues with dynamic batch samplers on small-to-medium datasets.
3. **Avoid Frequent Synchronizations**:
   - `Trainer` logs only every `log_every_steps` (`100` in `configs/full.yaml`) and evaluates every `eval_every_steps` (`1000`). Avoid setting `log_every_steps=1` during full runs, as `.item()` calls force CPU-GPU synchronization.
4. **System RAM Guardrails**:
   - Ensure sufficient free system RAM before launching multi-worker loaders or large dataset caches; monitor `ram_mb` and `peak_gpu_mem_mb` in `train_log.jsonl`.

---

## 5. Resumable Execution Procedures

Both local 4 GB GPU sessions (which may be interrupted by thermal limits or timeboxes) and remote/cloud GPU instances (e.g., preemptible/spot VMs) rely on `Trainer`'s atomic checkpointing.

### How Checkpointing & Resume Work
- **Atomic Saves**: `Trainer.save_checkpoint("last.pt")` writes to `.last.pt.tmp` and atomically replaces `last.pt` via `os.replace`, preventing corrupt checkpoints if interrupted mid-write.
- **Full State Captured**: Each checkpoint stores `model`, `optimizer`, `scheduler`, `scaler`, `global_step`, `epoch`, `best_val_loss`, Python/NumPy/PyTorch/CUDA `rng_state`, `config`, and `optimization_budget`.
- **Best Checkpoint**: Validation runs every `eval_every_steps` and updates `best.pt` whenever `val_loss < best_val_loss`.

### Resuming Locally or on Authorized Remote GPUs

1. **Verify Hardware & Environment**:
   ```bash
   python scripts/benchmark_gpu.py --config configs/full.yaml
   ```
2. **Run / Resume via Experiment Runner**:
   - Store checkpoints under `artifacts/checkpoints/<run_id>/` (e.g., `last.pt` and `best.pt`).
   - Pass `--resume` (or `resume_path=ckpt_dir / "last.pt"` in `Trainer.train(resume_path=...)`) to continue from the exact `global_step`, optimizer/scheduler state, and RNG state without restarting from step 0.
3. **Syncing Artifacts Between Local and Remote Environments**:
   - Before terminating a remote GPU instance, sync `artifacts/checkpoints/`, `artifacts/manifests/`, `artifacts/predictions/`, and `artifacts/metrics/` to persistent storage.
   - On a new host, verify the environment with `discover_hardware()` and `benchmark_gpu.py`, confirm `configs/full.yaml` matches the checkpoint's `optimization_budget`, and resume from `last.pt`.
