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
    measured_tokens_per_sec: float | None,
    cfg: ExperimentConfig,
    num_train_runs: int = 12,
    *,
    measured_steps_per_sec: float | None = None,
    non_pad_tokens_per_step: float | None = None,
    eval_overhead_sec_per_event: float = 15.0,
    checkpoint_overhead_sec_per_event: float = 2.0,
    misc_overhead_fraction: float = 0.05,
) -> dict[str, Any]:
    """Estimate per-run and total GPU-hours for a multi-run experiment.

    Prefers ``measured_steps_per_sec`` when available. Otherwise converts
    ``measured_tokens_per_sec`` (measured in non-pad target tokens/sec by
    :class:`~src.training.trainer.Trainer`) using ``non_pad_tokens_per_step``,
    which defaults to ``0.40 * tokens_per_step`` (accounting for source/target
    padding and dynamic token-budget efficiency). Adds periodic validation and
    checkpointing overhead.

    Args:
        measured_tokens_per_sec: Empirical training throughput in non-pad target
            tokens/sec (may be ``None`` if ``measured_steps_per_sec`` is given).
        cfg: Loaded :class:`~src.utils.config.ExperimentConfig`.
        num_train_runs: Number of training runs (default 12: 3 langs x 2 vocabs x 2 modes).
        measured_steps_per_sec: Optional empirical optimizer steps/sec (preferred).
        non_pad_tokens_per_step: Optional empirical non-pad target tokens per optimizer
            step. Defaults to ``0.40 * batch_tokens * grad_accum_steps``.
        eval_overhead_sec_per_event: Estimated seconds per validation pass.
        checkpoint_overhead_sec_per_event: Estimated seconds per checkpoint save.
        misc_overhead_fraction: Fractional overhead for data loading, logging, and GC.

    Returns:
        Dictionary containing token budgets, per-run hours, total hours, throughput
        units, estimation basis, and explicit overhead assumptions.
    """
    if num_train_runs <= 0:
        raise ValueError(f"num_train_runs must be positive, got {num_train_runs}")
    if measured_steps_per_sec is not None:
        if measured_steps_per_sec <= 0:
            raise ValueError(
                f"measured_steps_per_sec must be positive, got {measured_steps_per_sec}"
            )
    elif measured_tokens_per_sec is None or measured_tokens_per_sec <= 0:
        raise ValueError(
            f"measured_tokens_per_sec must be positive when measured_steps_per_sec is None, "
            f"got {measured_tokens_per_sec}"
        )
    if non_pad_tokens_per_step is not None and non_pad_tokens_per_step <= 0:
        raise ValueError(
            f"non_pad_tokens_per_step must be positive, got {non_pad_tokens_per_step}"
        )

    tcfg = cfg.training
    tokens_per_step = int(tcfg.batch_tokens) * int(tcfg.grad_accum_steps)
    effective_non_pad_tokens_per_step = (
        float(non_pad_tokens_per_step)
        if non_pad_tokens_per_step is not None
        else 0.40 * float(tokens_per_step)
    )
    tokens_per_run = int(tcfg.max_steps) * tokens_per_step
    non_pad_tokens_per_run = float(tcfg.max_steps) * effective_non_pad_tokens_per_step

    if measured_steps_per_sec is not None:
        train_seconds_per_run = float(tcfg.max_steps) / float(measured_steps_per_sec)
        effective_steps_per_sec = float(measured_steps_per_sec)
        estimation_basis = "measured_steps_per_sec"
        throughput_unit = "steps/sec"
    else:
        assert measured_tokens_per_sec is not None
        train_seconds_per_run = non_pad_tokens_per_run / float(measured_tokens_per_sec)
        effective_steps_per_sec = float(measured_tokens_per_sec) / effective_non_pad_tokens_per_step
        estimation_basis = "non_pad_tokens_per_sec"
        throughput_unit = "non_pad_target_tokens/sec"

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
        "measured_tokens_per_sec": (
            float(measured_tokens_per_sec) if measured_tokens_per_sec is not None else None
        ),
        "measured_steps_per_sec": (
            float(measured_steps_per_sec) if measured_steps_per_sec is not None else None
        ),
        "effective_steps_per_sec": round(effective_steps_per_sec, 4),
        "throughput_unit": throughput_unit,
        "estimation_basis": estimation_basis,
        "tokens_per_step": tokens_per_step,
        "non_pad_tokens_per_step": round(effective_non_pad_tokens_per_step, 2),
        "tokens_per_run": tokens_per_run,
        "non_pad_tokens_per_run": int(round(non_pad_tokens_per_run)),
        "total_tokens": tokens_per_run * int(num_train_runs),
        "train_hours_per_run": round(train_seconds_per_run / 3600.0, 4),
        "overhead_hours_per_run": round(overhead_seconds_per_run / 3600.0, 4),
        "per_run_hours": round(per_run_hours, 4),
        "total_hours": round(total_hours, 4),
        "assumptions": {
            "estimation_basis": estimation_basis,
            "throughput_unit": throughput_unit,
            "non_pad_token_fraction": round(
                effective_non_pad_tokens_per_step / float(max(1, tokens_per_step)), 4
            ),
            "eval_events_per_run": num_eval_events,
            "checkpoint_events_per_run": num_checkpoint_events,
            "eval_overhead_sec_per_event": float(eval_overhead_sec_per_event),
            "checkpoint_overhead_sec_per_event": float(checkpoint_overhead_sec_per_event),
            "misc_overhead_fraction": float(misc_overhead_fraction),
        },
    }
