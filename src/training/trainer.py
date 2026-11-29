"""Config-driven Transformer trainer with AMP, dynamic batching, and resume."""

from __future__ import annotations

import gc
import inspect
import json
import math
import os
import random
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from src.training.batching import DynamicTokenBatcher, collate_mt_batch
from src.training.scheduler import WarmupCosineScheduler, WarmupInverseSqrtScheduler
from src.utils.config import ExperimentConfig
from src.utils.repro import set_seed

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - optional dependency
    psutil = None


def get_optimization_budget(cfg: ExperimentConfig) -> dict[str, Any]:
    """Extract optimization-budget hyperparameters that must match across conditions."""
    t = cfg.training
    return {
        "max_steps": int(t.max_steps),
        "batch_tokens": int(t.batch_tokens),
        "max_batch_sentences": int(t.max_batch_sentences),
        "lr": float(t.lr),
        "warmup_steps": int(t.warmup_steps),
        "grad_accum_steps": int(t.grad_accum_steps),
        "weight_decay": float(t.weight_decay),
        "betas": [float(t.betas[0]), float(t.betas[1])],
        "grad_clip": float(t.grad_clip),
        "label_smoothing": float(t.label_smoothing),
    }


def verify_matched_optimization_budget(
    cfg_a: ExperimentConfig,
    cfg_b: ExperimentConfig,
) -> None:
    """Verify two ExperimentConfigs share an identical optimization budget.

    Raises:
        ValueError: If any optimization-budget hyperparameter differs.
    """
    budget_a = get_optimization_budget(cfg_a)
    budget_b = get_optimization_budget(cfg_b)
    mismatches = {
        k: (budget_a[k], budget_b[k])
        for k in budget_a
        if budget_a[k] != budget_b[k]
    }
    if mismatches:
        raise ValueError(
            f"Optimization budget mismatch between '{cfg_a.name}' and '{cfg_b.name}': "
            f"{mismatches}"
        )


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch_state = state["torch"]
        if isinstance(torch_state, torch.Tensor) and torch_state.device.type != "cpu":
            torch_state = torch_state.cpu()
        torch.set_rng_state(torch_state)
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = [
            s.cpu() if isinstance(s, torch.Tensor) and s.device.type != "cpu" else s
            for s in state["cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def _is_cuda_oom(exc: BaseException) -> bool:
    """Return True if `exc` represents a CUDA out-of-memory error."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
        return True
    return False


def _split_batch(
    batch: dict[str, Tensor],
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Split a collated MT batch along the batch dimension into two halves."""
    batch_size = int(next(iter(batch.values())).size(0))
    mid = batch_size // 2
    first = {k: v[:mid] for k, v in batch.items()}
    second = {k: v[mid:] for k, v in batch.items()}
    return first, second


def _get_resource_metrics(device: torch.device) -> dict[str, float]:
    peak_gpu_mem_mb = 0.0
    if device.type == "cuda" and torch.cuda.is_available():
        peak_gpu_mem_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)

    ram_mb = 0.0
    cpu_percent = 0.0
    if psutil is not None:
        proc = psutil.Process()
        ram_mb = float(proc.memory_info().rss) / (1024.0 ** 2)
        cpu_percent = float(psutil.cpu_percent(interval=None))

    return {
        "peak_gpu_mem_mb": round(peak_gpu_mem_mb, 2),
        "ram_mb": round(ram_mb, 2),
        "cpu_percent": round(cpu_percent, 2),
    }


class Trainer:
    """Config-driven sequence-to-sequence Transformer trainer.

    Supports AdamW optimization, warmup LR scheduling, gradient clipping,
    CUDA mixed precision (safe no-op on CPU), dynamic token-budget batching,
    gradient accumulation, periodic validation on FLORES dev, atomic checkpointing
    (`last.pt` and `best.pt`), exact resume, and JSONL metric/resource logging.
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: ExperimentConfig,
        train_pairs: Sequence[tuple[Sequence[int], Sequence[int]]],
        val_pairs: Sequence[tuple[Sequence[int], Sequence[int]]] | None = None,
        *,
        pad_id: int = 0,
        checkpoint_dir: str | Path | None = None,
        device: str | torch.device | None = None,
        scheduler_type: str = "inverse_sqrt",
        run_metadata: dict[str, Any] | None = None,
        on_epoch_start: Callable[[int], Sequence[tuple[Sequence[int], Sequence[int]]]] | None = None,
        tokenizer_fingerprint: str | None = None,
    ) -> None:
        self.cfg = cfg
        tcfg = cfg.training
        if tcfg.max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {tcfg.max_steps}")
        if tcfg.grad_accum_steps <= 0:
            raise ValueError(
                f"grad_accum_steps must be positive, got {tcfg.grad_accum_steps}"
            )

        set_seed(tcfg.seed)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.train_pairs = train_pairs
        self.val_pairs = val_pairs
        self.pad_id = int(pad_id)
        self.on_epoch_start = on_epoch_start
        self.run_metadata = dict(run_metadata or {})
        self.tokenizer_fingerprint = tokenizer_fingerprint

        self.checkpoint_dir = Path(checkpoint_dir or tcfg.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.checkpoint_dir / "train_log.jsonl"

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=tcfg.lr,
            betas=tuple(tcfg.betas),
            weight_decay=tcfg.weight_decay,
        )

        if scheduler_type == "inverse_sqrt":
            self.scheduler = WarmupInverseSqrtScheduler(
                self.optimizer,
                warmup_steps=tcfg.warmup_steps,
            )
        elif scheduler_type == "cosine":
            self.scheduler = WarmupCosineScheduler(
                self.optimizer,
                warmup_steps=tcfg.warmup_steps,
                max_steps=tcfg.max_steps,
            )
        else:
            raise ValueError(f"Unsupported scheduler_type: {scheduler_type}")

        mp = str(tcfg.mixed_precision).lower()
        self.use_amp = self.device.type == "cuda" and mp in ("fp16", "bf16")
        self.amp_dtype = torch.float16 if mp == "fp16" else torch.bfloat16
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(self.use_amp and self.amp_dtype == torch.float16),
        )

        self.criterion = nn.CrossEntropyLoss(
            ignore_index=self.pad_id,
            label_smoothing=float(tcfg.label_smoothing),
        )
        self.val_criterion = nn.CrossEntropyLoss(
            ignore_index=self.pad_id,
            reduction="sum",
        )

        self._forward_params = set(inspect.signature(self.model.forward).parameters)
        self._active_microbatch_tokens: int | None = None
        self.global_step = 0
        self.epoch = 0
        self._epoch_batch_idx = 0
        self.best_val_loss = float("inf")
        self.total_non_pad_src_tokens = 0
        self.total_non_pad_tgt_tokens = 0
        self.total_padded_tokens = 0
        self.total_samples_processed = 0
        self.total_microbatches = 0
        self.total_oom_recoveries = 0
        self.total_train_wall_sec = 0.0

    def _call_model(self, batch: dict[str, Tensor]) -> Tensor:
        src = batch["src"]
        tgt_in = batch["tgt_in"]
        src_pad_mask = batch["src_pad_mask"]
        tgt_pad_mask = batch["tgt_pad_mask"]

        if "src_pad_mask" in self._forward_params and "tgt_pad_mask" in self._forward_params:
            return self.model(
                src,
                tgt_in,
                src_pad_mask=src_pad_mask,
                tgt_pad_mask=tgt_pad_mask,
            )
        if (
            "src_key_padding_mask" in self._forward_params
            and "tgt_key_padding_mask" in self._forward_params
        ):
            return self.model(
                src,
                tgt_in,
                src_key_padding_mask=src_pad_mask,
                tgt_key_padding_mask=tgt_pad_mask,
            )
        return self.model(src, tgt_in)

    def _move_batch(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    def _make_loader(
        self,
        pairs: Sequence[tuple[Sequence[int], Sequence[int]]],
        epoch: int,
        shuffle: bool,
    ) -> DataLoader:
        tcfg = self.cfg.training
        max_seq_len = self.cfg.model.max_seq_len
        batcher = DynamicTokenBatcher(
            pairs,
            batch_tokens=tcfg.batch_tokens,
            max_batch_sentences=tcfg.max_batch_sentences,
            max_seq_len=max_seq_len,
            seed=tcfg.seed,
            epoch=epoch,
            shuffle=shuffle,
        )
        return DataLoader(
            pairs,  # type: ignore[arg-type]
            batch_sampler=batcher,
            num_workers=0,
            collate_fn=lambda b: collate_mt_batch(
                b,
                pad_id=self.pad_id,
                max_seq_len=max_seq_len,
            ),
        )

    def _append_log(self, record: dict[str, Any]) -> None:
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def save_checkpoint(self, filename: str = "last.pt") -> Path:
        """Atomically save training state to `checkpoint_dir / filename`."""
        ckpt_path = self.checkpoint_dir / filename
        tmp_path = self.checkpoint_dir / f".{filename}.tmp"
        payload = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step": self.global_step,
            "epoch": self.epoch,
            "epoch_batch_idx": self._epoch_batch_idx,
            "best_val_loss": self.best_val_loss,
            "rng_state": _capture_rng_state(),
            "config": self.cfg.to_dict(),
            "optimization_budget": get_optimization_budget(self.cfg),
            "run_metadata": self.run_metadata,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "total_non_pad_src_tokens": self.total_non_pad_src_tokens,
            "total_non_pad_tgt_tokens": self.total_non_pad_tgt_tokens,
            "total_padded_tokens": self.total_padded_tokens,
            "total_samples_processed": self.total_samples_processed,
            "total_microbatches": self.total_microbatches,
            "total_oom_recoveries": self.total_oom_recoveries,
            "total_train_wall_sec": self.total_train_wall_sec,
        }
        torch.save(payload, tmp_path)
        os.replace(tmp_path, ckpt_path)
        return ckpt_path

    def resume_from_checkpoint(
        self,
        checkpoint_path: str | Path,
        allow_missing_fingerprint: bool = False,
    ) -> None:
        """Restore model, optimizer, scheduler, scaler, counters, and RNG states."""
        payload = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )
        if self.tokenizer_fingerprint is not None:
            ckpt_fp = payload.get("tokenizer_fingerprint")
            if ckpt_fp is None:
                if not allow_missing_fingerprint:
                    raise ValueError(
                        "Checkpoint is missing 'tokenizer_fingerprint' while trainer "
                        f"requires {self.tokenizer_fingerprint!r}. Pass "
                        "allow_missing_fingerprint=True to override."
                    )
            elif ckpt_fp != self.tokenizer_fingerprint:
                raise ValueError(
                    f"Tokenizer fingerprint mismatch: checkpoint has {ckpt_fp!r}, "
                    f"expected {self.tokenizer_fingerprint!r}."
                )

        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        if "scaler" in payload:
            self.scaler.load_state_dict(payload["scaler"])
        self.global_step = int(payload["step"])
        self.epoch = int(payload["epoch"])
        self._epoch_batch_idx = int(payload.get("epoch_batch_idx", 0))
        self.best_val_loss = float(payload.get("best_val_loss", float("inf")))
        self.total_non_pad_src_tokens = int(payload.get("total_non_pad_src_tokens", 0))
        self.total_non_pad_tgt_tokens = int(payload.get("total_non_pad_tgt_tokens", 0))
        self.total_padded_tokens = int(payload.get("total_padded_tokens", 0))
        self.total_samples_processed = int(payload.get("total_samples_processed", 0))
        self.total_microbatches = int(payload.get("total_microbatches", 0))
        self.total_oom_recoveries = int(payload.get("total_oom_recoveries", 0))
        self.total_train_wall_sec = float(payload.get("total_train_wall_sec", 0.0))
        if "rng_state" in payload:
            _restore_rng_state(payload["rng_state"])

    @torch.no_grad()
    def evaluate(
        self,
        val_pairs: Sequence[tuple[Sequence[int], Sequence[int]]] | None = None,
    ) -> float:
        """Compute token-averaged cross-entropy loss on validation data (FLORES dev)."""
        pairs = val_pairs if val_pairs is not None else self.val_pairs
        if not pairs:
            raise ValueError("No validation pairs provided for evaluation.")

        was_training = self.model.training
        self.model.eval()
        loader = self._make_loader(pairs, epoch=0, shuffle=False)

        total_loss = 0.0
        total_tokens = 0

        for raw_batch in loader:
            batch = self._move_batch(raw_batch)
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                logits = self._call_model(batch)
                targets = batch["tgt_out"]
                loss_sum = self.val_criterion(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                )

            non_pad = int(targets.ne(self.pad_id).sum().item())
            total_loss += float(loss_sum.item())
            total_tokens += non_pad

        if was_training:
            self.model.train()

        if total_tokens == 0:
            return float("inf")
        return total_loss / float(total_tokens)

    def train(self, resume_path: str | Path | None = None) -> dict[str, Any]:
        """Run the training loop up to `cfg.training.max_steps`."""
        if resume_path is not None:
            self.resume_from_checkpoint(resume_path)

        tcfg = self.cfg.training
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

        micro_step = 0
        accum_loss = 0.0
        window_loss = 0.0
        window_steps = 0
        window_tokens = 0
        window_start_time = time.perf_counter()
        wall_anchor = window_start_time
        last_val_loss: float | None = None
        last_eval_step = -1

        def _flush_wall_time() -> None:
            nonlocal wall_anchor
            now = time.perf_counter()
            self.total_train_wall_sec += max(0.0, now - wall_anchor)
            wall_anchor = now

        while self.global_step < tcfg.max_steps:
            if self.on_epoch_start is not None:
                epoch_pairs = self.on_epoch_start(self.epoch)
            else:
                epoch_pairs = self.train_pairs

            loader = self._make_loader(epoch_pairs, epoch=self.epoch, shuffle=True)
            if len(loader) == 0:
                raise ValueError("Training dataset produced zero batches.")

            batches_to_skip = self._epoch_batch_idx
            for batch_idx, raw_batch in enumerate(loader):
                if batch_idx < batches_to_skip:
                    continue

                non_pad_src_tokens = int((~raw_batch["src_pad_mask"]).sum().item())
                non_pad_tgt_tokens = int(raw_batch["tgt_out"].ne(self.pad_id).sum().item())
                padded_tokens = (
                    int(raw_batch["src"].numel()) - non_pad_src_tokens
                ) + (
                    int(raw_batch["tgt_out"].numel()) - non_pad_tgt_tokens
                )
                batch_samples = int(raw_batch["src"].size(0))

                accum_loss += self._run_microbatch_with_oom_recovery(
                    raw_batch,
                    grad_accum_steps=tcfg.grad_accum_steps,
                    can_zero_grad=(micro_step % tcfg.grad_accum_steps == 0),
                )
                self._epoch_batch_idx = batch_idx + 1
                self.total_non_pad_src_tokens += non_pad_src_tokens
                self.total_non_pad_tgt_tokens += non_pad_tgt_tokens
                self.total_padded_tokens += padded_tokens
                self.total_samples_processed += batch_samples
                self.total_microbatches += 1

                window_tokens += non_pad_tgt_tokens
                micro_step += 1

                if micro_step % tcfg.grad_accum_steps != 0:
                    continue

                scale_before = self.scaler.get_scale()
                self.scaler.unscale_(self.optimizer)
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        tcfg.grad_clip,
                    )
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

                amp_skipped = (
                    self.scaler.is_enabled() and self.scaler.get_scale() < scale_before
                )
                if amp_skipped:
                    self._append_log(
                        {
                            "event": "amp_overflow_skip",
                            "step": self.global_step,
                            "epoch": self.epoch,
                            "scale_before": float(scale_before),
                            "scale_after": float(self.scaler.get_scale()),
                            "grad_norm": (
                                round(grad_norm, 6)
                                if math.isfinite(grad_norm)
                                else str(grad_norm)
                            ),
                        }
                    )
                    accum_loss = 0.0
                    continue

                self.scheduler.step()
                self.global_step += 1
                step_loss = accum_loss / float(tcfg.grad_accum_steps)
                accum_loss = 0.0
                window_loss += step_loss
                window_steps += 1

                if (
                    self.global_step % tcfg.log_every_steps == 0
                    or self.global_step == tcfg.max_steps
                ):
                    _flush_wall_time()
                    elapsed = max(1e-6, time.perf_counter() - window_start_time)
                    avg_loss = window_loss / float(max(1, window_steps))
                    record = {
                        "event": "train",
                        "step": self.global_step,
                        "epoch": self.epoch,
                        "loss": round(avg_loss, 6),
                        "lr": float(self.optimizer.param_groups[0]["lr"]),
                        "grad_norm": round(grad_norm, 6),
                        "step_time_sec": round(elapsed / float(max(1, window_steps)), 6),
                        "tokens_per_sec": round(float(window_tokens) / elapsed, 2),
                        "total_non_pad_src_tokens": self.total_non_pad_src_tokens,
                        "total_non_pad_tgt_tokens": self.total_non_pad_tgt_tokens,
                        "total_padded_tokens": self.total_padded_tokens,
                        "total_samples_processed": self.total_samples_processed,
                        "total_microbatches": self.total_microbatches,
                        "total_oom_recoveries": self.total_oom_recoveries,
                        "total_train_wall_sec": round(self.total_train_wall_sec, 6),
                        **_get_resource_metrics(self.device),
                    }
                    self._append_log(record)
                    window_loss = 0.0
                    window_steps = 0
                    window_tokens = 0
                    window_start_time = time.perf_counter()

                if (
                    self.val_pairs is not None
                    and self.global_step % tcfg.eval_every_steps == 0
                ):
                    last_val_loss = self._run_validation_step()
                    last_eval_step = self.global_step
                    window_start_time = time.perf_counter()

                if self.global_step % tcfg.save_every_steps == 0:
                    _flush_wall_time()
                    self.save_checkpoint("last.pt")
                    window_start_time = time.perf_counter()

                if self.global_step >= tcfg.max_steps:
                    break

            if self.global_step < tcfg.max_steps:
                self.epoch += 1
                self._epoch_batch_idx = 0

        if self.val_pairs is not None and last_eval_step != self.global_step:
            last_val_loss = self._run_validation_step()

        _flush_wall_time()
        last_ckpt = self.save_checkpoint("last.pt")
        return {
            "final_step": self.global_step,
            "final_epoch": self.epoch,
            "best_val_loss": self.best_val_loss,
            "last_val_loss": last_val_loss,
            "last_checkpoint": str(last_ckpt),
            "best_checkpoint": str(self.checkpoint_dir / "best.pt"),
            "log_path": str(self.log_path),
            "total_non_pad_src_tokens": self.total_non_pad_src_tokens,
            "total_non_pad_tgt_tokens": self.total_non_pad_tgt_tokens,
            "total_padded_tokens": self.total_padded_tokens,
            "total_samples_processed": self.total_samples_processed,
            "total_microbatches": self.total_microbatches,
            "total_oom_recoveries": self.total_oom_recoveries,
            "total_train_wall_sec": round(self.total_train_wall_sec, 6),
        }

    def _snapshot_grads_cpu(self) -> dict[int, Tensor | None]:
        return {
            id(p): (p.grad.detach().cpu().clone() if p.grad is not None else None)
            for p in self.model.parameters()
            if p.requires_grad
        }

    def _restore_grads_from_cpu(self, snapshot: dict[int, Tensor | None]) -> None:
        for p in self.model.parameters():
            if not p.requires_grad:
                continue
            snap = snapshot.get(id(p))
            if snap is None:
                p.grad = None
            else:
                p.grad = snap.to(device=p.device, dtype=p.dtype)

    def _try_microbatch(
        self,
        batch: dict[str, Tensor],
        *,
        grad_accum_steps: int,
        split_divisor: int,
    ) -> float:
        """Execute a single forward/backward pass for a micro-batch."""
        del split_divisor  # Token-weighted loss uses total_microbatch_tokens instead.
        batch = self._move_batch(batch)
        sub_tokens = int(batch["tgt_out"].ne(self.pad_id).sum().item())
        if sub_tokens == 0:
            return 0.0

        total_tokens = (
            self._active_microbatch_tokens
            if self._active_microbatch_tokens is not None
            else sub_tokens
        )
        weight = float(sub_tokens) / float(max(1, total_tokens))

        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.use_amp,
        ):
            logits = self._call_model(batch)
            loss = self.criterion(
                logits.reshape(-1, logits.size(-1)),
                batch["tgt_out"].reshape(-1),
            )
        scaled_loss = loss * (weight / float(grad_accum_steps))
        self.scaler.scale(scaled_loss).backward()
        return float(loss.item()) * weight

    def _run_microbatch_with_oom_recovery(
        self,
        batch: dict[str, Tensor],
        *,
        grad_accum_steps: int,
        can_zero_grad: bool = False,
    ) -> float:
        """Run forward/backward on a micro-batch, splitting in half on CUDA OOM.

        Preserves exact token-weighted gradients and RNG state across OOM splits,
        and snapshots prior ``.grad`` tensors on CPU when ``allow_zero_grad=False``
        so mid-backward OOMs never partially or doubly accumulate gradients.
        Re-raises if the micro-batch already has size ``<= 1``.
        """
        total_microbatch_tokens = int(batch["tgt_out"].ne(self.pad_id).sum().item())
        prev_active_tokens = self._active_microbatch_tokens
        self._active_microbatch_tokens = total_microbatch_tokens

        total_loss = 0.0
        pending: list[tuple[dict[str, Tensor], int, bool]] = [
            (batch, 1, can_zero_grad)
        ]

        try:
            while pending:
                sub_batch, split_divisor, allow_zero_grad = pending.pop()
                batch_size = int(next(iter(sub_batch.values())).size(0))
                torch_rng_state = torch.get_rng_state()
                cuda_rng_state = (
                    torch.cuda.get_rng_state(self.device)
                    if self.device.type == "cuda" and torch.cuda.is_available()
                    else None
                )
                # Only snapshot gradients to CPU when already inside an active OOM split;
                # proactive cloning on every accumulated microbatch exhausts Windows commit memory.
                grad_snapshot = (
                    self._snapshot_grads_cpu()
                    if (not allow_zero_grad and split_divisor > 1)
                    else None
                )
                oom_exc: BaseException | None = None
                try:
                    total_loss += self._try_microbatch(
                        sub_batch,
                        grad_accum_steps=grad_accum_steps,
                        split_divisor=split_divisor,
                    )
                    del grad_snapshot
                    continue
                except Exception as exc:
                    if (
                        not _is_cuda_oom(exc)
                        or batch_size <= 1
                        or (not allow_zero_grad and grad_snapshot is None)
                    ):
                        raise
                    oom_exc = exc

                # Release traceback/autograd references outside the except block
                # before emptying the CUDA cache and retrying smaller halves.
                del oom_exc
                self.optimizer.zero_grad(set_to_none=True)
                gc.collect()
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if grad_snapshot is not None:
                    self._restore_grads_from_cpu(grad_snapshot)
                    del grad_snapshot

                torch.set_rng_state(torch_rng_state)
                if (
                    cuda_rng_state is not None
                    and self.device.type == "cuda"
                    and torch.cuda.is_available()
                ):
                    torch.cuda.set_rng_state(cuda_rng_state, self.device)

                self.total_oom_recoveries += 1
                first_half, second_half = _split_batch(sub_batch)
                next_divisor = split_divisor * 2
                mid = batch_size // 2
                warnings.warn(
                    f"CUDA OOM on micro-batch size {batch_size} at step {self.global_step}; "
                    f"splitting into ({mid}, {batch_size - mid}) with divisor={next_divisor}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._append_log(
                    {
                        "event": "oom_recovery",
                        "step": self.global_step,
                        "epoch": self.epoch,
                        "batch_size": batch_size,
                        "split_sizes": [mid, batch_size - mid],
                        "split_divisor": next_divisor,
                    }
                )
                # Push second half first so first half executes next (LIFO stack).
                pending.append((second_half, next_divisor, False))
                pending.append((first_half, next_divisor, allow_zero_grad))
        finally:
            self._active_microbatch_tokens = prev_active_tokens

        return total_loss

    def _run_validation_step(self) -> float:
        val_loss = self.evaluate()
        is_best = val_loss < self.best_val_loss
        if is_best:
            self.best_val_loss = val_loss
            self.save_checkpoint("best.pt")

        record = {
            "event": "val",
            "step": self.global_step,
            "epoch": self.epoch,
            "val_loss": round(val_loss, 6),
            "val_ppl": round(math.exp(min(val_loss, 20.0)), 4),
            "best_val_loss": round(self.best_val_loss, 6),
            "is_best": is_best,
            **_get_resource_metrics(self.device),
        }
        self._append_log(record)
        return val_loss
