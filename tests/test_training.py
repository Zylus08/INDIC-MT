"""Unit tests for dynamic batching, LR schedulers, and Trainer."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from src.training.batching import DynamicTokenBatcher, collate_mt_batch
from src.training.scheduler import WarmupCosineScheduler, WarmupInverseSqrtScheduler
from src.training.trainer import (
    Trainer,
    get_optimization_budget,
    verify_matched_optimization_budget,
)
from src.utils.config import ExperimentConfig, ModelConfig, TrainingConfig


class TinySeq2SeqTransformer(nn.Module):
    """Minimal Transformer seq2seq model for unit testing."""

    def __init__(
        self,
        vocab_size: int = 32,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 1,
        max_seq_len: int = 32,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=64,
            dropout=0.0,
            batch_first=True,
        )
        self.out_proj = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        src: Tensor,
        tgt_in: Tensor,
        src_pad_mask: Tensor | None = None,
        tgt_pad_mask: Tensor | None = None,
    ) -> Tensor:
        src_pos = torch.arange(src.size(1), device=src.device).unsqueeze(0)
        tgt_pos = torch.arange(tgt_in.size(1), device=tgt_in.device).unsqueeze(0)
        src_emb = self.tok_emb(src) + self.pos_emb(src_pos)
        tgt_emb = self.tok_emb(tgt_in) + self.pos_emb(tgt_pos)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(
            tgt_in.size(1), device=tgt_in.device
        )
        hidden = self.transformer(
            src_emb,
            tgt_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_pad_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_pad_mask,
        )
        return self.out_proj(hidden)


def _make_synthetic_pairs(
    num_pairs: int = 24,
    vocab_size: int = 32,
    seed: int = 123,
) -> list[tuple[list[int], list[int]]]:
    gen = torch.Generator().manual_seed(seed)
    pairs: list[tuple[list[int], list[int]]] = []
    bos_id, eos_id = 1, 2
    for i in range(num_pairs):
        length = 4 + (i % 7)
        tokens = torch.randint(3, vocab_size, (length,), generator=gen).tolist()
        src = [bos_id] + tokens + [eos_id]
        tgt = [bos_id] + list(reversed(tokens)) + [eos_id]
        pairs.append((src, tgt))
    return pairs


def _make_tiny_config(
    tmp_path: Path,
    *,
    max_steps: int = 20,
    batch_tokens: int = 128,
    max_batch_sentences: int = 4,
    lr: float = 5e-3,
    warmup_steps: int = 4,
    grad_clip: float = 1.0,
    grad_accum_steps: int = 1,
    eval_every_steps: int = 10,
    save_every_steps: int = 10,
    log_every_steps: int = 5,
    seed: int = 42,
) -> ExperimentConfig:
    return ExperimentConfig(
        name="unit_test",
        model=ModelConfig(
            d_model=32,
            nhead=4,
            num_encoder_layers=1,
            num_decoder_layers=1,
            dim_feedforward=64,
            dropout=0.0,
            max_seq_len=32,
        ),
        training=TrainingConfig(
            seed=seed,
            max_steps=max_steps,
            batch_tokens=batch_tokens,
            max_batch_sentences=max_batch_sentences,
            lr=lr,
            warmup_steps=warmup_steps,
            weight_decay=0.0,
            betas=(0.9, 0.98),
            label_smoothing=0.0,
            grad_clip=grad_clip,
            grad_accum_steps=grad_accum_steps,
            mixed_precision="fp16",
            eval_every_steps=eval_every_steps,
            save_every_steps=save_every_steps,
            log_every_steps=log_every_steps,
            num_workers=0,
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
    )


def test_dynamic_token_batcher_limits_and_determinism() -> None:
    pairs = _make_synthetic_pairs(num_pairs=30)
    batch_tokens = 64
    max_sentences = 4

    b1 = DynamicTokenBatcher(
        pairs,
        batch_tokens=batch_tokens,
        max_batch_sentences=max_sentences,
        seed=7,
        epoch=0,
    )
    b2 = DynamicTokenBatcher(
        pairs,
        batch_tokens=batch_tokens,
        max_batch_sentences=max_sentences,
        seed=7,
        epoch=0,
    )
    b_next_epoch = DynamicTokenBatcher(
        pairs,
        batch_tokens=batch_tokens,
        max_batch_sentences=max_sentences,
        seed=7,
        epoch=1,
    )

    batches_1 = list(b1)
    batches_2 = list(b2)
    batches_next = list(b_next_epoch)

    assert batches_1 == batches_2
    assert batches_1 != batches_next

    seen_indices: list[int] = []
    for batch_idx in batches_1:
        assert 1 <= len(batch_idx) <= max_sentences
        max_len = max(max(len(pairs[i][0]), len(pairs[i][1])) for i in batch_idx)
        if len(batch_idx) > 1:
            assert len(batch_idx) * max_len <= batch_tokens
        seen_indices.extend(batch_idx)

    assert sorted(seen_indices) == list(range(len(pairs)))


def test_collate_mt_batch_shapes_masks_and_truncation() -> None:
    batch = [
        ([1, 5, 6, 7, 2], [1, 8, 9, 2]),
        ([1, 4, 2], [1, 10, 11, 12, 13, 2]),
    ]
    out = collate_mt_batch(batch, pad_id=0, max_seq_len=5)

    assert set(out.keys()) == {
        "src",
        "tgt_in",
        "tgt_out",
        "src_pad_mask",
        "tgt_pad_mask",
    }
    assert out["src"].shape == (2, 5)
    assert out["tgt_in"].shape == (2, 4)
    assert out["tgt_out"].shape == (2, 4)
    assert out["src_pad_mask"].dtype == torch.bool
    assert out["tgt_pad_mask"].dtype == torch.bool

    # Second sample src had length 3 -> last 2 positions are padded
    assert torch.equal(
        out["src_pad_mask"][1],
        torch.tensor([False, False, False, True, True]),
    )
    # First sample tgt was [1, 8, 9, 2] -> tgt_in=[1, 8, 9, 0], tgt_out=[8, 9, 2, 0]
    assert torch.equal(out["tgt_in"][0], torch.tensor([1, 8, 9, 0]))
    assert torch.equal(out["tgt_out"][0], torch.tensor([8, 9, 2, 0]))
    assert torch.equal(
        out["tgt_pad_mask"][0],
        torch.tensor([False, False, False, True]),
    )


def test_lr_warmup_inverse_sqrt_and_cosine_curves() -> None:
    param = nn.Parameter(torch.zeros(2, 2))
    opt1 = torch.optim.SGD([param], lr=1e-3)
    sched1 = WarmupInverseSqrtScheduler(opt1, warmup_steps=5)

    lrs1 = [opt1.param_groups[0]["lr"]]
    for _ in range(10):
        opt1.step()
        sched1.step()
        lrs1.append(opt1.param_groups[0]["lr"])

    # Warmup increases linearly to base_lr at step 5 (index 4)
    assert lrs1[0] == pytest.approx(1e-3 * 1 / 5)
    assert lrs1[4] == pytest.approx(1e-3)
    assert lrs1[0] < lrs1[1] < lrs1[2] < lrs1[3] < lrs1[4]
    # Inverse sqrt decay after warmup
    assert lrs1[4] > lrs1[5] > lrs1[6] > lrs1[10]
    assert lrs1[9] == pytest.approx(1e-3 * math.sqrt(5) / math.sqrt(10))

    opt2 = torch.optim.SGD([param], lr=1e-3)
    sched2 = WarmupCosineScheduler(opt2, warmup_steps=4, max_steps=10, min_lr_ratio=0.1)
    lrs2 = [opt2.param_groups[0]["lr"]]
    for _ in range(9):
        opt2.step()
        sched2.step()
        lrs2.append(opt2.param_groups[0]["lr"])

    assert lrs2[3] == pytest.approx(1e-3)
    assert lrs2[-1] == pytest.approx(1e-4)


def test_trainer_overfit_loss_decreases_and_jsonl_logs(tmp_path: Path) -> None:
    pairs = _make_synthetic_pairs(num_pairs=8, vocab_size=32)
    cfg = _make_tiny_config(
        tmp_path,
        max_steps=30,
        batch_tokens=256,
        max_batch_sentences=8,
        lr=8e-3,
        warmup_steps=5,
        eval_every_steps=15,
        save_every_steps=15,
        log_every_steps=5,
    )
    model = TinySeq2SeqTransformer(vocab_size=32, d_model=32, nhead=4, num_layers=1)
    trainer = Trainer(
        model,
        cfg,
        train_pairs=pairs,
        val_pairs=pairs[:4],
        pad_id=0,
        device="cpu",
    )

    initial_val_loss = trainer.evaluate()
    summary = trainer.train()
    final_val_loss = summary["last_val_loss"]

    assert summary["final_step"] == 30
    assert final_val_loss is not None
    assert final_val_loss < initial_val_loss
    assert Path(summary["last_checkpoint"]).exists()
    assert Path(summary["best_checkpoint"]).exists()

    log_path = Path(summary["log_path"])
    assert log_path.exists()
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    train_records = [r for r in records if r["event"] == "train"]
    val_records = [r for r in records if r["event"] == "val"]

    assert len(train_records) == 6
    assert len(val_records) == 2
    assert train_records[-1]["loss"] < train_records[0]["loss"]
    for rec in train_records:
        assert rec["step_time_sec"] > 0.0
        assert rec["tokens_per_sec"] > 0.0
        assert "peak_gpu_mem_mb" in rec
        assert "ram_mb" in rec


def test_trainer_gradient_clipping(tmp_path: Path) -> None:
    pairs = _make_synthetic_pairs(num_pairs=4, vocab_size=32)
    cfg = _make_tiny_config(
        tmp_path,
        max_steps=3,
        batch_tokens=128,
        max_batch_sentences=4,
        lr=1e-3,
        warmup_steps=1,
        grad_clip=0.05,
        eval_every_steps=100,
        save_every_steps=100,
        log_every_steps=1,
    )
    model = TinySeq2SeqTransformer(vocab_size=32, d_model=32, nhead=4, num_layers=1)
    trainer = Trainer(model, cfg, train_pairs=pairs, pad_id=0, device="cpu")

    seen_norms: list[float] = []
    orig_clip = torch.nn.utils.clip_grad_norm_

    def _spy_clip(parameters, max_norm, *args, **kwargs):
        norm = orig_clip(parameters, max_norm, *args, **kwargs)
        seen_norms.append(float(norm))
        # Verify post-clip norm is bounded by max_norm
        post_norm = math.sqrt(
            sum(
                float(p.grad.detach().pow(2).sum().item())
                for p in model.parameters()
                if p.grad is not None
            )
        )
        assert post_norm <= max_norm + 1e-4
        return norm

    monkeypatch_orig = torch.nn.utils.clip_grad_norm_
    torch.nn.utils.clip_grad_norm_ = _spy_clip
    try:
        trainer.train()
    finally:
        torch.nn.utils.clip_grad_norm_ = monkeypatch_orig

    assert len(seen_norms) == 3
    assert any(n > 0.05 for n in seen_norms)


def test_trainer_checkpoint_save_and_exact_resume(tmp_path: Path) -> None:
    pairs = _make_synthetic_pairs(num_pairs=12, vocab_size=32)

    # 1. Uninterrupted run for 12 steps
    cfg_full = _make_tiny_config(
        tmp_path / "full",
        max_steps=12,
        grad_accum_steps=2,
        eval_every_steps=6,
        save_every_steps=6,
        log_every_steps=6,
        seed=99,
    )
    torch.manual_seed(777)
    base_model = TinySeq2SeqTransformer(vocab_size=32, d_model=32, nhead=4, num_layers=1)
    model_full = copy.deepcopy(base_model)
    trainer_full = Trainer(
        model_full,
        cfg_full,
        train_pairs=pairs,
        val_pairs=pairs[:4],
        pad_id=0,
        device="cpu",
    )
    summary_full = trainer_full.train()

    # 2. Interrupted run: train 6 steps, then resume to 12 steps
    cfg_part = _make_tiny_config(
        tmp_path / "resumed",
        max_steps=6,
        grad_accum_steps=2,
        eval_every_steps=6,
        save_every_steps=6,
        log_every_steps=6,
        seed=99,
    )
    model_part = copy.deepcopy(base_model)
    trainer_part = Trainer(
        model_part,
        cfg_part,
        train_pairs=pairs,
        val_pairs=pairs[:4],
        pad_id=0,
        device="cpu",
    )
    summary_part = trainer_part.train()
    ckpt = torch.load(summary_part["last_checkpoint"], map_location="cpu", weights_only=False)
    for key in (
        "model",
        "optimizer",
        "scheduler",
        "scaler",
        "step",
        "epoch",
        "best_val_loss",
        "rng_state",
    ):
        assert key in ckpt
    assert ckpt["step"] == 6

    cfg_resume = _make_tiny_config(
        tmp_path / "resumed",
        max_steps=12,
        grad_accum_steps=2,
        eval_every_steps=6,
        save_every_steps=6,
        log_every_steps=6,
        seed=99,
    )
    model_resumed = TinySeq2SeqTransformer(vocab_size=32, d_model=32, nhead=4, num_layers=1)
    trainer_resumed = Trainer(
        model_resumed,
        cfg_resume,
        train_pairs=pairs,
        val_pairs=pairs[:4],
        pad_id=0,
        device="cpu",
    )
    summary_resumed = trainer_resumed.train(resume_path=summary_part["last_checkpoint"])

    assert summary_resumed["final_step"] == 12
    assert summary_resumed["last_val_loss"] == pytest.approx(
        summary_full["last_val_loss"], abs=1e-5
    )
    for p_full, p_res in zip(model_full.parameters(), model_resumed.parameters()):
        assert torch.allclose(p_full, p_res, atol=1e-5)


def test_matched_optimization_budget_enforcement(tmp_path: Path) -> None:
    cfg_canonical = _make_tiny_config(tmp_path / "a", max_steps=100, batch_tokens=4096)
    cfg_dropout = _make_tiny_config(tmp_path / "b", max_steps=100, batch_tokens=4096)
    verify_matched_optimization_budget(cfg_canonical, cfg_dropout)
    assert get_optimization_budget(cfg_canonical) == get_optimization_budget(cfg_dropout)

    cfg_mismatch = _make_tiny_config(tmp_path / "c", max_steps=200, batch_tokens=4096)
    with pytest.raises(ValueError, match="Optimization budget mismatch"):
        verify_matched_optimization_budget(cfg_canonical, cfg_mismatch)
