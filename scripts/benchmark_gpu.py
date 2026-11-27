"""Benchmark Seq2SeqTransformer throughput, peak VRAM, and checkpoint overhead.

Benchmarks representative forward + backward + optimizer steps across precision
modes (``fp32``, ``fp16``, and ``bf16`` if supported) and batch token budgets
(``1024``, ``2048``, ``4096``), measures checkpoint save/load overhead, and
writes a JSON report to ``artifacts/manifests/gpu_benchmark.json``.

Safely falls back to CPU if CUDA is unavailable and records that explicitly.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

# Ensure repository root is importable when invoked as `python scripts/benchmark_gpu.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch.optim import AdamW

from src.models.transformer import Seq2SeqTransformer, create_padding_mask
from src.utils.config import ExperimentConfig, load_config
from src.utils.hardware import discover_hardware, estimate_experiment_hours
from src.utils.repro import set_seed


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _benchmark_single_config(
    *,
    cfg: ExperimentConfig,
    vocab_size: int,
    seq_len: int,
    token_budget: int,
    precision: str,
    device: torch.device,
    warmup_steps: int,
    measure_steps: int,
    seed: int,
) -> dict[str, Any]:
    """Run warmup + timed forward/backward/step iterations for one (precision, budget)."""
    if device.type == "cpu" and precision != "fp32":
        return {
            "precision": precision,
            "token_budget": token_budget,
            "status": "skipped",
            "reason": "Mixed precision benchmark skipped during CPU fallback.",
        }

    if device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        return {
            "precision": precision,
            "token_budget": token_budget,
            "status": "skipped",
            "reason": "CUDA device does not support bfloat16.",
        }

    set_seed(seed)
    batch_size = max(1, token_budget // seq_len)
    actual_tokens = batch_size * seq_len

    use_amp = device.type == "cuda" and precision in ("fp16", "bf16")
    amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    model: Seq2SeqTransformer | None = None
    optimizer: AdamW | None = None
    try:
        model = Seq2SeqTransformer(
            src_vocab_size=vocab_size,
            tgt_vocab_size=vocab_size,
            config=cfg.model,
        ).to(device)
        model.train()
        optimizer = AdamW(
            model.parameters(),
            lr=cfg.training.lr,
            betas=tuple(cfg.training.betas),
            weight_decay=cfg.training.weight_decay,
        )
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(use_amp and amp_dtype == torch.float16),
        )

        src = torch.randint(4, vocab_size, (batch_size, seq_len), device=device)
        tgt_in = torch.randint(4, vocab_size, (batch_size, seq_len), device=device)
        tgt_out = torch.randint(4, vocab_size, (batch_size, seq_len), device=device)
        src_pad_mask = create_padding_mask(src, pad_id=0)
        tgt_pad_mask = create_padding_mask(tgt_in, pad_id=0)

        def _step() -> None:
            optimizer.zero_grad(set_to_none=True)  # type: ignore[union-attr]
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=use_amp,
            ):
                logits = model(  # type: ignore[misc]
                    src,
                    tgt_in,
                    src_key_padding_mask=src_pad_mask,
                    tgt_key_padding_mask=tgt_pad_mask,
                )
                loss = Seq2SeqTransformer.compute_loss(
                    logits,
                    tgt_out,
                    pad_id=0,
                    label_smoothing=cfg.training.label_smoothing,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)  # type: ignore[arg-type]
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),  # type: ignore[union-attr]
                cfg.training.grad_clip,
            )
            scaler.step(optimizer)  # type: ignore[arg-type]
            scaler.update()

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        for _ in range(warmup_steps):
            _step()

        _sync_if_cuda(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        start = time.perf_counter()
        for _ in range(measure_steps):
            _step()
        _sync_if_cuda(device)
        elapsed = max(1e-6, time.perf_counter() - start)

        peak_allocated_mb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0**2)
            if device.type == "cuda"
            else 0.0
        )
        peak_reserved_mb = (
            float(torch.cuda.max_memory_reserved(device)) / (1024.0**2)
            if device.type == "cuda"
            else 0.0
        )
        tokens_per_sec = float(actual_tokens * measure_steps) / elapsed
        mean_step_ms = (elapsed / float(measure_steps)) * 1000.0
        est = estimate_experiment_hours(tokens_per_sec, cfg, num_train_runs=12)

        return {
            "precision": precision,
            "token_budget": token_budget,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "actual_tokens_per_step": actual_tokens,
            "status": "ok",
            "mean_step_time_ms": round(mean_step_ms, 3),
            "tokens_per_sec": round(tokens_per_sec, 2),
            "peak_vram_mb": round(peak_allocated_mb, 2),
            "peak_allocated_mb": round(peak_allocated_mb, 2),
            "peak_reserved_mb": round(peak_reserved_mb, 2),
            "estimated_per_run_hours": est["per_run_hours"],
            "estimated_total_12_runs_hours": est["total_hours"],
        }
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and device.type == "cuda":
            torch.cuda.empty_cache()
            return {
                "precision": precision,
                "token_budget": token_budget,
                "batch_size": batch_size,
                "seq_len": seq_len,
                "status": "oom",
                "error": str(exc),
            }
        raise
    finally:
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _benchmark_checkpoint_overhead(
    cfg: ExperimentConfig,
    vocab_size: int,
    device: torch.device,
    trials: int = 3,
) -> dict[str, Any]:
    """Measure atomic checkpoint save and load latency for a representative model."""
    model = Seq2SeqTransformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        config=cfg.model,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.training.lr)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": 1000,
        "epoch": 1,
        "best_val_loss": 2.5,
        "config": cfg.to_dict(),
    }

    save_times: list[float] = []
    load_times: list[float] = []
    ckpt_size_bytes = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        ckpt_path = tmp_root / "benchmark_ckpt.pt"
        staging_path = tmp_root / ".benchmark_ckpt.pt.tmp"

        for _ in range(trials):
            t0 = time.perf_counter()
            torch.save(payload, staging_path)
            os.replace(staging_path, ckpt_path)
            save_times.append(time.perf_counter() - t0)

            ckpt_size_bytes = ckpt_path.stat().st_size

            t1 = time.perf_counter()
            loaded = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(loaded["model"])
            _sync_if_cuda(device)
            load_times.append(time.perf_counter() - t1)

    return {
        "trials": trials,
        "checkpoint_size_mb": round(ckpt_size_bytes / (1024.0**2), 2),
        "mean_save_sec": round(sum(save_times) / len(save_times), 4),
        "mean_load_sec": round(sum(load_times) / len(load_times), 4),
    }


def run_benchmark(
    cfg: ExperimentConfig,
    *,
    vocab_size: int = 16000,
    seq_len: int = 64,
    token_budgets: list[int] | None = None,
    precisions: list[str] | None = None,
    warmup_steps: int = 3,
    measure_steps: int = 10,
    seed: int = 42,
    force_cpu: bool = False,
) -> dict[str, Any]:
    """Execute the full GPU (or CPU fallback) benchmark suite and return the report."""
    budgets = token_budgets or [1024, 2048, 4096]
    precision_modes = precisions or ["fp32", "fp16", "bf16"]
    effective_seq_len = min(seq_len, cfg.model.max_seq_len)

    hardware = discover_hardware()
    cuda_ok = torch.cuda.is_available() and not force_cpu
    device = torch.device("cuda" if cuda_ok else "cpu")
    fallback_reason: str | None = None
    if force_cpu:
        fallback_reason = "CPU execution explicitly requested via --cpu-fallback."
    elif not torch.cuda.is_available():
        fallback_reason = "CUDA is not available in the current PyTorch environment."

    results: list[dict[str, Any]] = []
    for precision in precision_modes:
        for budget in budgets:
            results.append(
                _benchmark_single_config(
                    cfg=cfg,
                    vocab_size=vocab_size,
                    seq_len=effective_seq_len,
                    token_budget=budget,
                    precision=precision,
                    device=device,
                    warmup_steps=warmup_steps,
                    measure_steps=measure_steps,
                    seed=seed,
                )
            )

    ckpt_overhead = _benchmark_checkpoint_overhead(
        cfg=cfg,
        vocab_size=vocab_size,
        device=device,
    )

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config_name": cfg.name,
        "model_config": {
            "vocab_size": vocab_size,
            "d_model": cfg.model.d_model,
            "nhead": cfg.model.nhead,
            "num_encoder_layers": cfg.model.num_encoder_layers,
            "num_decoder_layers": cfg.model.num_decoder_layers,
            "dim_feedforward": cfg.model.dim_feedforward,
            "max_seq_len": cfg.model.max_seq_len,
        },
        "execution_device": str(device),
        "fallback_to_cpu": device.type == "cpu",
        "fallback_reason": fallback_reason,
        "hardware": hardware,
        "benchmark_params": {
            "seq_len": effective_seq_len,
            "warmup_steps": warmup_steps,
            "measure_steps": measure_steps,
            "token_budgets": budgets,
            "precisions": precision_modes,
            "seed": seed,
        },
        "throughput_results": results,
        "checkpoint_overhead": ckpt_overhead,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark INDIC-MT Seq2SeqTransformer GPU/CPU performance."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "full.yaml",
        help="Path to ExperimentConfig YAML (default: configs/full.yaml).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=16000,
        help="Representative shared vocabulary size (default: 16000).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=64,
        help="Sequence length for synthetic benchmark batches (default: 64).",
    )
    parser.add_argument(
        "--token-budgets",
        type=int,
        nargs="+",
        default=[1024, 2048, 4096],
        help="Batch token budgets to benchmark (default: 1024 2048 4096).",
    )
    parser.add_argument(
        "--precisions",
        type=str,
        nargs="+",
        default=["fp32", "fp16", "bf16"],
        help="Precision modes to benchmark (default: fp32 fp16 bf16).",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=3,
        help="Number of warmup steps before timing (default: 3).",
    )
    parser.add_argument(
        "--measure-steps",
        type=int,
        default=10,
        help="Number of timed steps per configuration (default: 10).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for synthetic batch generation (default: 42).",
    )
    parser.add_argument(
        "--cpu-fallback",
        action="store_true",
        help="Force CPU fallback mode even if CUDA is available.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "artifacts" / "manifests" / "gpu_benchmark.json",
        help="Output JSON report path (default: artifacts/manifests/gpu_benchmark.json).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config) if args.config.exists() else ExperimentConfig()
    report = run_benchmark(
        cfg,
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        token_budgets=args.token_budgets,
        precisions=args.precisions,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        seed=args.seed,
        force_cpu=args.cpu_fallback,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"Benchmark complete (device={report['execution_device']}, "
        f"fallback_to_cpu={report['fallback_to_cpu']}). Report written to {output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
