"""Learning rate schedulers with linear warmup for Transformer training."""

from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


class WarmupInverseSqrtScheduler(LRScheduler):
    """Linear warmup followed by inverse square-root decay (Vaswani et al.).

    During warmup (``1 <= step <= warmup_steps``):
        ``lr = base_lr * (step / warmup_steps)``
    After warmup (``step > warmup_steps``):
        ``lr = base_lr * sqrt(warmup_steps) / sqrt(step)``

    At ``step == warmup_steps``, both branches evaluate to ``base_lr``.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        last_epoch: int = -1,
    ) -> None:
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
        self.warmup_steps = int(warmup_steps)
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        step = max(1, self.last_epoch + 1)
        if self.warmup_steps > 0 and step <= self.warmup_steps:
            scale = step / float(self.warmup_steps)
        else:
            warmup_ref = float(max(1, self.warmup_steps))
            scale = (warmup_ref ** 0.5) * (float(step) ** -0.5)
        return [base_lr * scale for base_lr in self.base_lrs]


class WarmupCosineScheduler(LRScheduler):
    """Linear warmup followed by cosine decay down to ``min_lr_ratio * base_lr``."""

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        max_steps: int,
        min_lr_ratio: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        if not 0.0 <= min_lr_ratio <= 1.0:
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")

        self.warmup_steps = int(warmup_steps)
        self.max_steps = int(max_steps)
        self.min_lr_ratio = float(min_lr_ratio)
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        step = max(1, self.last_epoch + 1)
        if self.warmup_steps > 0 and step <= self.warmup_steps:
            scale = step / float(self.warmup_steps)
        else:
            decay_steps = max(1, self.max_steps - self.warmup_steps)
            progress = min(1.0, float(step - self.warmup_steps) / float(decay_steps))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            scale = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine
        return [base_lr * scale for base_lr in self.base_lrs]
