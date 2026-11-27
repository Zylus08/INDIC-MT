"""Hardware discovery and experiment runtime estimation utilities."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

from src.utils.config import ExperimentConfig

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - optional dependency
    psutil = None


def _query_nvidia_smi() -> dict[str, Any]:
    """Query NVIDIA driver and GPU details via ``nvidia-smi`` if available."""
    nvsmi_path = shutil.which("nvidia-smi")
    if not nvsmi_path:
        return {"available": False, "driver_version": None, "gpus": []}

    cmd = [
        nvsmi_path,
        "--query-gpu=name,memory.total,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "available": False,
            "driver_version": None,
            "gpus": [],
            "error": str(exc),
        }

    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "available": False,
            "driver_version": None,
            "gpus": [],
            "error": proc.stderr.strip() or f"exit code {proc.returncode}",
        }

    gpus: list[dict[str, Any]] = []
    driver_version: str | None = None
    for idx, line in enumerate(proc.stdout.strip().splitlines()):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        name, mem_mb_str, drv, compute_cap = parts[:4]
        if driver_version is None and drv and drv != "[N/A]":
            driver_version = drv
        try:
            mem_mb = float(mem_mb_str)
        except ValueError:
            mem_mb = 0.0
        gpus.append(
            {
                "index": idx,
                "name": name,
                "vram_mb": round(mem_mb, 2),
                "vram_gb": round(mem_mb / 1024.0, 2),
                "compute_capability": None if compute_cap == "[N/A]" else compute_cap,
            }
        )

    return {
        "available": len(gpus) > 0,
        "driver_version": driver_version,
        "gpus": gpus,
    }


def _query_pytorch_cuda() -> dict[str, Any]:
    """Inspect PyTorch version, CUDA availability, VRAM, and mixed-precision support."""
    try:
        import torch
    except ImportError as exc:
        return {
            "torch_available": False,
            "torch_version": None,
            "cuda_available": False,
            "cuda_version": None,
            "cudnn_version": None,
            "device_count": 0,
            "device_name": "cpu",
            "vram_gb": 0.0,
            "fp16_supported": False,
            "bf16_supported": False,
            "devices": [],
            "error": str(exc),
        }

    cuda_available = bool(torch.cuda.is_available())
    bf16_supported = bool(cuda_available and torch.cuda.is_bf16_supported())
    fp16_supported = cuda_available

    devices: list[dict[str, Any]] = []
    if cuda_available:
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            vram_bytes = int(props.total_memory)
            devices.append(
                {
                    "index": idx,
                    "name": props.name,
                    "vram_bytes": vram_bytes,
                    "vram_gb": round(vram_bytes / (1024.0**3), 2),
                    "compute_capability": f"{props.major}.{props.minor}",
                    "multi_processor_count": int(props.multi_processor_count),
                    "fp16_supported": True,
                    "bf16_supported": bf16_supported,
                }
            )

    cudnn_ver: int | None = None
    if cuda_available and torch.backends.cudnn.is_available():
        cudnn_ver = torch.backends.cudnn.version()

    return {
        "torch_available": True,
        "torch_version": str(torch.__version__),
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "cudnn_version": cudnn_ver,
        "device_count": len(devices),
        "device_name": devices[0]["name"] if devices else "cpu",
        "vram_gb": devices[0]["vram_gb"] if devices else 0.0,
        "fp16_supported": fp16_supported,
        "bf16_supported": bf16_supported,
        "devices": devices,
    }


def discover_hardware(disk_path: str | Path | None = None) -> dict[str, Any]:
    """Inspect host CPU, RAM, disk space, NVIDIA driver/GPU, and PyTorch CUDA capabilities.

    Args:
        disk_path: Optional filesystem path whose disk usage should be inspected.
            Defaults to the current working directory.

    Returns:
        Dictionary summarizing system, CPU, memory, disk, ``nvidia-smi``, and
        PyTorch/CUDA capabilities.
    """
    target_path = Path(disk_path) if disk_path is not None else Path.cwd()
    disk = shutil.disk_usage(target_path)

    ram_total_gb: float | None = None
    ram_available_gb: float | None = None
    physical_cores: int | None = None
    if psutil is not None:
        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / (1024.0**3), 2)
        ram_available_gb = round(vm.available / (1024.0**3), 2)
        physical_cores = psutil.cpu_count(logical=False)

    return {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
        },
        "cpu": {
            "logical_cores": os.cpu_count(),
            "physical_cores": physical_cores,
        },
        "ram": {
            "total_gb": ram_total_gb,
            "available_gb": ram_available_gb,
        },
        "disk": {
            "path": str(target_path.resolve()),
            "total_gb": round(disk.total / (1024.0**3), 2),
            "used_gb": round(disk.used / (1024.0**3), 2),
            "free_gb": round(disk.free / (1024.0**3), 2),
        },
        "nvidia_smi": _query_nvidia_smi(),
        "pytorch": _query_pytorch_cuda(),
    }


def estimate_experiment_hours(
    measured_tokens_per_sec: float,
    cfg: ExperimentConfig,
    num_train_runs: int = 12,
    *,
    eval_overhead_sec_per_event: float = 15.0,
    checkpoint_overhead_sec_per_event: float = 2.0,
    misc_overhead_fraction: float = 0.05,
) -> dict[str, Any]:
    """Estimate per-run and total GPU-hours for a multi-run experiment.

    Uses ``cfg.training.max_steps * cfg.training.batch_tokens * cfg.training.grad_accum_steps``
    as the token budget per run, then adds periodic validation and checkpointing
    overhead.

    Args:
        measured_tokens_per_sec: Empirical training throughput in tokens/sec.
        cfg: Loaded :class:`~src.utils.config.ExperimentConfig`.
        num_train_runs: Number of training runs (default 12: 3 langs x 2 vocabs x 2 modes).
        eval_overhead_sec_per_event: Estimated seconds per validation pass.
        checkpoint_overhead_sec_per_event: Estimated seconds per checkpoint save.
        misc_overhead_fraction: Fractional overhead for data loading, logging, and GC.

    Returns:
        Dictionary containing token budgets, per-run hours, total hours, and
        explicit overhead assumptions.
    """
    if measured_tokens_per_sec <= 0:
        raise ValueError(
            f"measured_tokens_per_sec must be positive, got {measured_tokens_per_sec}"
        )
    if num_train_runs <= 0:
        raise ValueError(f"num_train_runs must be positive, got {num_train_runs}")

    tcfg = cfg.training
    tokens_per_step = int(tcfg.batch_tokens) * int(tcfg.grad_accum_steps)
    tokens_per_run = int(tcfg.max_steps) * tokens_per_step
    train_seconds_per_run = float(tokens_per_run) / float(measured_tokens_per_sec)

    eval_every = max(1, int(tcfg.eval_every_steps))
    save_every = max(1, int(tcfg.save_every_steps))
    num_eval_events = int(tcfg.max_steps) // eval_every + (
        1 if int(tcfg.max_steps) % eval_every != 0 else 0
    )
    num_checkpoint_events = int(tcfg.max_steps) // save_every + 1

    overhead_seconds_per_run = (
        num_eval_events * float(eval_overhead_sec_per_event)
        + num_checkpoint_events * float(checkpoint_overhead_sec_per_event)
        + train_seconds_per_run * float(misc_overhead_fraction)
    )
    total_seconds_per_run = train_seconds_per_run + overhead_seconds_per_run

    per_run_hours = total_seconds_per_run / 3600.0
    total_hours = per_run_hours * num_train_runs

    return {
        "experiment_name": cfg.name,
        "num_train_runs": int(num_train_runs),
        "measured_tokens_per_sec": float(measured_tokens_per_sec),
        "tokens_per_step": tokens_per_step,
        "tokens_per_run": tokens_per_run,
        "total_tokens": tokens_per_run * int(num_train_runs),
        "train_hours_per_run": round(train_seconds_per_run / 3600.0, 4),
        "overhead_hours_per_run": round(overhead_seconds_per_run / 3600.0, 4),
        "per_run_hours": round(per_run_hours, 4),
        "total_hours": round(total_hours, 4),
        "assumptions": {
            "eval_events_per_run": num_eval_events,
            "checkpoint_events_per_run": num_checkpoint_events,
            "eval_overhead_sec_per_event": float(eval_overhead_sec_per_event),
            "checkpoint_overhead_sec_per_event": float(checkpoint_overhead_sec_per_event),
            "misc_overhead_fraction": float(misc_overhead_fraction),
        },
    }
