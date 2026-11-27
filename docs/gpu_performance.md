# GPU Performance Engineering Guide

This guide documents hardware discovery, memory/precision tradeoffs, throughput optimization, and resumable execution procedures for **INDIC-MT** (`Seq2SeqTransformer` training and evaluation).

> [!IMPORTANT]
> **No Fabricated Numbers**: Measured throughput (`tokens/sec`), peak VRAM (`MB`), and checkpoint latencies are **pending** until `scripts/benchmark_gpu.py` is executed on the target CUDA environment. Do not extrapolate or assume throughput figures before running the benchmark.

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

### Measured Benchmark Results

| Environment | Device / VRAM | Precision | Token Budget | Tokens/sec | Peak VRAM (MB) | Est. 12-Run Total (hrs) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Local Laptop GPU | RTX 3050 Laptop (4 GB) | `fp16` / `fp32` | `1024`–`4096` | *Pending (`benchmark_gpu.py`)* | *Pending* | *Pending* |
| Cloud GPU | T4 (16 GB) / L4 (24 GB) / A100 | `fp16` / `bf16` | `2048`–`4096` | *Pending (`benchmark_gpu.py`)* | *Pending* | *Pending* |

---

## 2. Safe Batch Sizes & Token Budgets (4 GB VRAM vs. Cloud GPUs)

The default `Seq2SeqTransformer` (`d_model=256`, `nhead=4`, `3+3` layers, `dim_feedforward=1024`, `max_seq_len=128`, shared vocab `8000` or `16000`) is compact, but activation memory scales quadratically with sequence length in self/cross-attention and linearly with `batch_size * seq_len * vocab_size` in the output projection and cross-entropy loss.

### Recommended Starting Profiles

| Hardware Tier | Typical VRAM | `batch_tokens` | `max_batch_sentences` | `grad_accum_steps` | Effective Tokens / Step | `mixed_precision` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **4 GB Laptop GPU** (e.g., RTX 3050 Laptop) | 4 GB | `1024`–`2048` | `32`–`64` | `4`–`8` (to match `8192`) | `8192` | `fp16` |
| **Mid-Range Cloud GPU** (e.g., T4) | 16 GB | `4096` | `64` | `2` | `8192` | `fp16` |
| **Modern Cloud GPU** (e.g., L4, A10G, A100) | 24–80 GB | `4096`–`8192` | `64`–`128` | `1`–`2` | `8192` | `bf16` (or `fp16`) |

> [!TIP]
> **Preserving Optimization Budget**: Across all experimental conditions (A–D), keep the effective tokens per optimizer step (`batch_tokens * grad_accum_steps`) and `max_steps` identical. When lowering `batch_tokens` to fit 4 GB VRAM (e.g., `4096 -> 2048`), double `grad_accum_steps` (`2 -> 4`) so `verify_matched_optimization_budget()` remains satisfied.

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
