"""M1.3 forensic audit regression tests for release freeze."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from src.analysis.stats import compute_condition_comparisons
from src.analysis.tables import build_table_4_3_1_rows
from src.analysis.visualize import generate_experiment_summary, plot_robustness_comparison
from src.models.transformer import Seq2SeqTransformer
from src.tokenization.bpe_tokenizer import SubwordTokenizer, train_bpe_tokenizer
from src.training.trainer import Trainer
from src.utils.config import (
    DataConfig,
    EvaluationConfig,
    ExperimentConfig,
    ModelConfig,
    TokenizerConfig,
    TrainingConfig,
)
from src.utils.hardware import estimate_experiment_hours


def _make_cfg(tmp_path: Path, max_steps: int = 4, grad_accum_steps: int = 1) -> ExperimentConfig:
    return ExperimentConfig(
        name="m13_test",
        data=DataConfig(languages=["hi"], raw_dir=str(tmp_path), processed_dir=str(tmp_path)),
        tokenizer=TokenizerConfig(vocab_sizes=[300], output_dir=str(tmp_path / "tok")),
        model=ModelConfig(
            d_model=32,
            nhead=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
            dim_feedforward=64,
            max_seq_len=32,
        ),
        training=TrainingConfig(
            seed=42,
            max_steps=max_steps,
            batch_tokens=128,
            max_batch_sentences=4,
            lr=1e-3,
            warmup_steps=1,
            grad_accum_steps=grad_accum_steps,
            eval_every_steps=max_steps,
            save_every_steps=max_steps,
            log_every_steps=1,
            mixed_precision="no",
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
        evaluation=EvaluationConfig(beam_width=1, max_decode_len=16),
    )


def test_tokenizer_fingerprint_rejects_incompatible_same_size_vocab(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, max_steps=2)
    cfg.tokenizer.min_frequency = 1
    texts_a = ["hello world india " * 5, "machine translation test " * 5, "canonical tokenization " * 5]
    texts_b = ["completely different corpus " * 5, "tamil bengali hindi " * 5, "stochastic dropout " * 5]

    tok_a_dir = train_bpe_tokenizer(texts_a, vocab_size=300, output_dir=tmp_path / "tok_a", cfg=cfg.tokenizer)
    tok_b_dir = train_bpe_tokenizer(texts_b, vocab_size=300, output_dir=tmp_path / "tok_b", cfg=cfg.tokenizer)

    tok_a = SubwordTokenizer.from_dir(tok_a_dir)
    tok_b = SubwordTokenizer.from_dir(tok_b_dir)
    assert tok_a.vocab_size == tok_b.vocab_size == 300
    assert tok_a.fingerprint != tok_b.fingerprint

    pairs = [([1, 4, 5, 2], [1, 4, 5, 2]), ([1, 6, 7, 2], [1, 6, 7, 2])]
    model = Seq2SeqTransformer(300, 300, config=cfg.model)
    trainer = Trainer(
        model=model,
        cfg=cfg,
        train_pairs=pairs,
        val_pairs=pairs,
        pad_id=0,
        checkpoint_dir=tmp_path / "ckpt_fp",
        tokenizer_fingerprint=tok_a.fingerprint,
    )
    summary = trainer.train()

    # Same fingerprint resumes cleanly
    model2 = Seq2SeqTransformer(300, 300, config=cfg.model)
    trainer_ok = Trainer(
        model=model2,
        cfg=cfg,
        train_pairs=pairs,
        val_pairs=pairs,
        pad_id=0,
        checkpoint_dir=tmp_path / "ckpt_fp",
        tokenizer_fingerprint=tok_a.fingerprint,
    )
    trainer_ok.resume_from_checkpoint(summary["last_checkpoint"])

    # Incompatible same-size tokenizer fingerprint MUST be rejected
    trainer_bad = Trainer(
        model=model2,
        cfg=cfg,
        train_pairs=pairs,
        val_pairs=pairs,
        pad_id=0,
        checkpoint_dir=tmp_path / "ckpt_fp",
        tokenizer_fingerprint=tok_b.fingerprint,
    )
    with pytest.raises(ValueError, match="Tokenizer fingerprint mismatch"):
        trainer_bad.resume_from_checkpoint(summary["last_checkpoint"])


def test_oom_recovery_uneven_tokens_preserves_exact_gradients(tmp_path: Path) -> None:
    # Batch has 2 samples with very different target lengths: [10 tokens, 2 tokens]
    pairs = [
        ([1, 4, 5, 6, 2], [1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 2]),
        ([1, 7, 8, 2], [1, 20, 2]),
    ]

    cfg_ref = _make_cfg(tmp_path / "ref", max_steps=1)
    cfg_ref.model.dropout = 0.0
    m_ref = Seq2SeqTransformer(32, 32, config=cfg_ref.model)
    state0 = {k: v.clone() for k, v in m_ref.state_dict().items()}
    t_ref = Trainer(m_ref, cfg_ref, train_pairs=pairs, val_pairs=pairs, pad_id=0, checkpoint_dir=tmp_path / "ref_ckpt", device="cpu")
    t_ref_sum = t_ref.train()
    cfg_oom = _make_cfg(tmp_path / "oom", max_steps=1)
    cfg_oom.model.dropout = 0.0
    m_oom = Seq2SeqTransformer(32, 32, config=cfg_oom.model)
    m_oom.load_state_dict(state0)
    t_oom = Trainer(m_oom, cfg_oom, train_pairs=pairs, val_pairs=pairs, pad_id=0, checkpoint_dir=tmp_path / "oom_ckpt", device="cpu")

    orig_try = t_oom._try_microbatch
    calls = {"n": 0}

    def _inject_oom_on_first(batch, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            for p in m_oom.parameters():
                if p.requires_grad:
                    p.grad = torch.ones_like(p) * 999.0
                    break
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (injected)")
        return orig_try(batch, *args, **kwargs)

    with patch.object(t_oom, "_try_microbatch", side_effect=_inject_oom_on_first):
        summary = t_oom.train()

    assert summary["total_oom_recoveries"] == 1
    assert summary["last_val_loss"] == pytest.approx(t_ref_sum["last_val_loss"], abs=1e-4)
    for p_r, p_o in zip(m_ref.parameters(), m_oom.parameters()):
        assert torch.allclose(p_r, p_o, atol=5e-4)


def test_hardware_projection_uses_consistent_units() -> None:
    cfg = ExperimentConfig()
    est_steps = estimate_experiment_hours(10000.0, cfg, num_train_runs=1, measured_steps_per_sec=2.0)
    assert est_steps["throughput_unit"] == "steps/sec"
    assert est_steps["effective_steps_per_sec"] == 2.0
    assert abs(est_steps["train_hours_per_run"] - (20_000 / 2.0 / 3600.0)) < 1e-4

    est_tok = estimate_experiment_hours(4000.0, cfg, num_train_runs=1)
    assert est_tok["throughput_unit"] == "non_pad_target_tokens/sec"
    assert est_tok["non_pad_tokens_per_run"] < 163_840_000


def test_nested_metrics_and_robustness_gain_formula(tmp_path: Path) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    scores = {
        "A": (20.0, 45.0),
        "B": (22.0, 47.0),
        "C": (14.0, 38.0),
        "D": (19.0, 44.0),
    }
    for cond, (b, c) in scores.items():
        (metrics_dir / f"exp_hi_v8000_cond{cond}_s42.json").write_text(
            json.dumps({
                "eval_id": f"exp_hi_v8000_cond{cond}_s42",
                "language": "hi",
                "vocab_size": 8000,
                "condition": cond,
                "bleu": {"score": b},
                "chrfpp": {"score": c},
            }),
            encoding="utf-8",
        )

    comp = compute_condition_comparisons({"A": 20.0, "B": 22.0, "C": 14.0, "D": 19.0})
    assert comp["training_effect"] == pytest.approx(2.0)
    assert comp["canonical_robustness_loss"] == pytest.approx(6.0)
    assert comp["stochastic_robustness_loss"] == pytest.approx(3.0)
    assert comp["robustness_gain"] == pytest.approx(3.0)

    # Verify table & summary extract nested {"score": ...}
    records = [json.loads(p.read_text(encoding="utf-8")) for p in metrics_dir.glob("*.json")]
    rows = build_table_4_3_1_rows(records)
    hi_8k = next(r for r in rows if "Hindi" in r["Language"] and str(r["Vocab Size"]) == "8000")
    assert hi_8k["Cond A (BLEU)"] == "20.00"
    assert hi_8k["Cond D (BLEU)"] == "19.00"

    manifest = {
        "experiment_name": "exp",
        "training_runs": [],
        "evaluation_runs": [
            {
                "eval_id": f"exp_hi_v8000_cond{c}_s42",
                "language": "hi",
                "vocab_size": 8000,
                "condition": c,
                "metrics_path": str(metrics_dir / f"exp_hi_v8000_cond{c}_s42.json"),
            }
            for c in ("A", "B", "C", "D")
        ],
    }
    summary_md = generate_experiment_summary(manifest, metrics_dir, tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "20.00" in summary_md
    assert "19.00" in summary_md

    import pandas as pd
    df = pd.DataFrame([{"language": "hi", "vocab_size": 8000, "A": 20.0, "B": 22.0, "C": 14.0, "D": 19.0, "A_minus_C": 6.0, "B_minus_D": 3.0}])
    out_png = plot_robustness_comparison(df, tmp_path / "robustness.png")
    assert out_png.exists() and out_png.stat().st_size > 0
