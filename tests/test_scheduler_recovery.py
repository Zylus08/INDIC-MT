"""Unit and recovery tests for scripts/run_scheduler.py and mid-epoch resumption."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import scripts.run_scheduler as run_scheduler
from src.models.transformer import Seq2SeqTransformer
from src.training.trainer import Trainer
from src.utils.config import (
    DataConfig,
    EvaluationConfig,
    ExperimentConfig,
    ModelConfig,
    TokenizerConfig,
    TrainingConfig,
    save_config,
)
from src.utils.manifest import generate_experiment_manifest


def _make_test_config(tmp_path: Path, *, max_steps: int = 4) -> tuple[ExperimentConfig, Path]:
    cfg = ExperimentConfig(
        name="sched_test",
        data=DataConfig(
            languages=["hi"],
            raw_dir=str(tmp_path / "raw"),
            processed_dir=str(tmp_path / "processed"),
        ),
        tokenizer=TokenizerConfig(
            vocab_sizes=[8000],
            dropout_p=0.1,
            perturbation_seed=123,
            output_dir=str(tmp_path / "tokenizers"),
        ),
        model=ModelConfig(
            d_model=32,
            nhead=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
            dim_feedforward=64,
            max_seq_len=16,
        ),
        training=TrainingConfig(
            seed=42,
            max_steps=max_steps,
            batch_tokens=64,
            max_batch_sentences=2,
            lr=1e-3,
            warmup_steps=1,
            eval_every_steps=2,
            save_every_steps=2,
            log_every_steps=1,
            mixed_precision="no",
            checkpoint_dir=str(tmp_path / "checkpoints"),
        ),
        evaluation=EvaluationConfig(
            beam_width=1,
            max_decode_len=16,
            predictions_dir=str(tmp_path / "predictions"),
            metrics_dir=str(tmp_path / "metrics"),
        ),
        manifests_dir=str(tmp_path / "manifests"),
        figures_dir=str(tmp_path / "figures"),
    )
    cfg_path = tmp_path / "sched_test.yaml"
    save_config(cfg, cfg_path)
    return cfg, cfg_path


def _write_complete_train(run_spec: dict, max_steps: int, *, include_best: bool = True) -> None:
    ckpt_dir = Path(run_spec["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "last.pt").write_bytes(b"ckpt-last")
    if include_best:
        (ckpt_dir / "best.pt").write_bytes(b"ckpt-best")
    with open(ckpt_dir / "train_log.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"event": "train", "step": max_steps, "loss": 1.0}) + "\n")
        f.write(json.dumps({"event": "val", "step": max_steps, "val_loss": 1.0}) + "\n")


def _write_complete_eval(eval_spec: dict) -> None:
    pred_path = Path(eval_spec["prediction_path"])
    met_path = Path(eval_spec["metrics_path"])
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    met_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path.write_text(json.dumps({"id": 0, "hyp": "ok"}) + "\n", encoding="utf-8")
    met_path.write_text(
        json.dumps({"eval_id": eval_spec["eval_id"], "bleu": {"score": 12.3}, "chrfpp": {"score": 34.5}}),
        encoding="utf-8",
    )


def test_cpu_guard_refuses_without_allow_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, cfg_path = _make_test_config(tmp_path)
    monkeypatch.setattr(run_scheduler.torch.cuda, "is_available", lambda: False)

    called: list[list[str]] = []
    monkeypatch.setattr(
        run_scheduler.subprocess,
        "run",
        lambda cmd, check=True: called.append(cmd) or SimpleNamespace(returncode=0),
    )

    with pytest.raises(SystemExit) as exc_info:
        run_scheduler.main(["--config", str(cfg_path), "--execute"])

    assert exc_info.value.code != 0
    assert called == []
    stderr = capsys.readouterr().err
    assert ".venv-cuda" in stderr
    assert "--allow-cpu" in stderr


def test_cpu_guard_allows_with_flag_and_eval_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, cfg_path = _make_test_config(tmp_path)
    manifest = generate_experiment_manifest(cfg)
    monkeypatch.setattr(run_scheduler.torch.cuda, "is_available", lambda: False)

    launched: list[tuple[str, str]] = []

    def _fake_run(cmd: list[str], check: bool = True) -> SimpleNamespace:
        mode = cmd[cmd.index("--mode") + 1]
        run_id = cmd[cmd.index("--id") + 1]
        launched.append((mode, run_id))
        if mode == "train":
            spec = next(r for r in manifest["training_runs"] if r["run_id"] == run_id)
            _write_complete_train(spec, cfg.training.max_steps)
        else:
            spec = next(e for e in manifest["evaluation_runs"] if e["eval_id"] == run_id)
            _write_complete_eval(spec)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_scheduler.subprocess, "run", _fake_run)

    # --eval-only should not be blocked by the training CPU guard
    run_scheduler.main(["--config", str(cfg_path), "--execute", "--eval-only"])
    assert launched == []

    # --allow-cpu should allow training execution on CPU
    run_scheduler.main(["--config", str(cfg_path), "--execute", "--allow-cpu"])
    assert [m for m, _ in launched] == ["train", "train", "eval", "eval", "eval", "eval"]


def test_partial_and_corrupt_runs_not_marked_complete(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt_run"
    ckpt_dir.mkdir(parents=True)
    run_spec = {"checkpoint_dir": str(ckpt_dir)}

    # Missing files
    assert not run_scheduler.is_training_complete(run_spec, max_steps=10)

    # Partial run: step < max_steps
    (ckpt_dir / "last.pt").write_bytes(b"last")
    (ckpt_dir / "best.pt").write_bytes(b"best")
    (ckpt_dir / "train_log.jsonl").write_text(
        json.dumps({"event": "train", "step": 6}) + "\n",
        encoding="utf-8",
    )
    assert not run_scheduler.is_training_complete(run_spec, max_steps=10)

    # Corrupt JSONL log
    (ckpt_dir / "train_log.jsonl").write_text('{"step": 10\n', encoding="utf-8")
    assert not run_scheduler.is_training_complete(run_spec, max_steps=10)

    # step >= max_steps with val event, but missing best.pt
    (ckpt_dir / "best.pt").unlink()
    (ckpt_dir / "train_log.jsonl").write_text(
        json.dumps({"event": "train", "step": 10}) + "\n"
        + json.dumps({"event": "val", "step": 10}) + "\n",
        encoding="utf-8",
    )
    assert not run_scheduler.is_training_complete(run_spec, max_steps=10)
    assert not run_scheduler.is_training_complete(run_spec, max_steps=10, require_best=False)

    # No val event and require_best=False -> complete
    (ckpt_dir / "train_log.jsonl").write_text(
        json.dumps({"event": "train", "step": 10}) + "\n",
        encoding="utf-8",
    )
    assert run_scheduler.is_training_complete(run_spec, max_steps=10, require_best=False)

    # With best.pt -> complete under default require_best=True
    (ckpt_dir / "best.pt").write_bytes(b"best")
    assert run_scheduler.is_training_complete(run_spec, max_steps=10)

    # Eval completion checks
    pred_path = tmp_path / "preds.jsonl"
    met_path = tmp_path / "metrics.json"
    eval_spec = {"prediction_path": str(pred_path), "metrics_path": str(met_path)}

    assert not run_scheduler.is_eval_complete(eval_spec)

    pred_path.write_text('{"id": 0}\n', encoding="utf-8")
    met_path.write_text("{corrupt", encoding="utf-8")
    assert not run_scheduler.is_eval_complete(eval_spec)

    met_path.write_text(json.dumps({"bleu": {"score": 1.0}}), encoding="utf-8")
    assert not run_scheduler.is_eval_complete(eval_spec)

    met_path.write_text(
        json.dumps({"bleu": {"score": 1.0}, "chrfpp": {"score": 2.0}}),
        encoding="utf-8",
    )
    assert run_scheduler.is_eval_complete(eval_spec)


def test_mid_epoch_resumption_with_trainer(tmp_path: Path) -> None:
    # 12 pairs with max_batch_sentences=2 -> 6 batches per epoch.
    # Stop at step 2 (mid-epoch 0), then resume to max_steps=5.
    cfg, _ = _make_test_config(tmp_path, max_steps=2)
    train_pairs = [([1, 4, 5, 2], [1, 6, 7, 2]) for _ in range(12)]
    val_pairs = [([1, 4, 5, 2], [1, 6, 7, 2]) for _ in range(4)]

    ckpt_dir = tmp_path / "mid_epoch_ckpt"
    model1 = Seq2SeqTransformer(src_vocab_size=32, tgt_vocab_size=32, config=cfg.model)
    trainer1 = Trainer(
        model=model1,
        cfg=cfg,
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        pad_id=0,
        checkpoint_dir=ckpt_dir,
        device="cpu",
    )
    res1 = trainer1.train()
    assert res1["final_step"] == 2
    assert trainer1.epoch == 0
    assert trainer1._epoch_batch_idx == 2

    # Resume with max_steps=5
    cfg_resumed, _ = _make_test_config(tmp_path, max_steps=5)
    model2 = Seq2SeqTransformer(src_vocab_size=32, tgt_vocab_size=32, config=cfg_resumed.model)
    trainer2 = Trainer(
        model=model2,
        cfg=cfg_resumed,
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        pad_id=0,
        checkpoint_dir=ckpt_dir,
        device="cpu",
    )
    res2 = trainer2.train(resume_path=ckpt_dir / "last.pt")
    assert res2["final_step"] == 5
    assert trainer2.epoch == 0
    assert trainer2._epoch_batch_idx == 5
    assert run_scheduler.is_training_complete({"checkpoint_dir": str(ckpt_dir)}, max_steps=5)


def test_partial_experiment_recovery_resumes_only_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, cfg_path = _make_test_config(tmp_path, max_steps=4)
    manifest = generate_experiment_manifest(cfg)
    train_runs = manifest["training_runs"]
    eval_runs = manifest["evaluation_runs"]

    # Train run 0: complete; Train run 1: partial (step 2 < 4)
    _write_complete_train(train_runs[0], max_steps=4)
    partial_dir = Path(train_runs[1]["checkpoint_dir"])
    partial_dir.mkdir(parents=True, exist_ok=True)
    (partial_dir / "last.pt").write_bytes(b"partial")
    (partial_dir / "train_log.jsonl").write_text(
        json.dumps({"event": "train", "step": 2}) + "\n",
        encoding="utf-8",
    )

    # Eval run 0: complete; Eval run 1: corrupt metrics.json; Eval runs 2 & 3: missing
    _write_complete_eval(eval_runs[0])
    Path(eval_runs[1]["prediction_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(eval_runs[1]["prediction_path"]).write_text('{"id": 0}\n', encoding="utf-8")
    Path(eval_runs[1]["metrics_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(eval_runs[1]["metrics_path"]).write_text("{bad json", encoding="utf-8")

    monkeypatch.setattr(run_scheduler.torch.cuda, "is_available", lambda: False)
    launched: list[tuple[str, str]] = []

    def _fake_run(cmd: list[str], check: bool = True) -> SimpleNamespace:
        mode = cmd[cmd.index("--mode") + 1]
        run_id = cmd[cmd.index("--id") + 1]
        launched.append((mode, run_id))
        if mode == "train":
            spec = next(r for r in train_runs if r["run_id"] == run_id)
            _write_complete_train(spec, cfg.training.max_steps)
        else:
            spec = next(e for e in eval_runs if e["eval_id"] == run_id)
            _write_complete_eval(spec)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_scheduler.subprocess, "run", _fake_run)

    run_scheduler.main(["--config", str(cfg_path), "--execute", "--allow-cpu"])

    assert launched == [
        ("train", train_runs[1]["run_id"]),
        ("eval", eval_runs[1]["eval_id"]),
        ("eval", eval_runs[2]["eval_id"]),
        ("eval", eval_runs[3]["eval_id"]),
    ]


def test_checkpoint_reuse_ac_and_bd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, cfg_path = _make_test_config(tmp_path, max_steps=4)
    manifest = generate_experiment_manifest(cfg)
    by_cond = {e["condition"]: e for e in manifest["evaluation_runs"]}

    # A & C reuse the canonical checkpoint; B & D reuse the bpe_dropout checkpoint
    assert by_cond["A"]["train_run_id"] == by_cond["C"]["train_run_id"]
    assert by_cond["A"]["checkpoint_path"] == by_cond["C"]["checkpoint_path"]
    assert by_cond["B"]["train_run_id"] == by_cond["D"]["train_run_id"]
    assert by_cond["B"]["checkpoint_path"] == by_cond["D"]["checkpoint_path"]
    assert by_cond["A"]["checkpoint_path"] != by_cond["B"]["checkpoint_path"]

    # C & D share deterministic perturbation_seed
    assert by_cond["C"]["infer_mode"] == "perturbed"
    assert by_cond["D"]["infer_mode"] == "perturbed"
    assert by_cond["C"]["perturbation_seed"] == cfg.tokenizer.perturbation_seed
    assert by_cond["D"]["perturbation_seed"] == cfg.tokenizer.perturbation_seed

    # Only canonical training checkpoint exists -> --eval-only runs only A and C
    canonical_train = next(
        r for r in manifest["training_runs"] if r["run_id"] == by_cond["A"]["train_run_id"]
    )
    _write_complete_train(canonical_train, max_steps=4)

    monkeypatch.setattr(run_scheduler.torch.cuda, "is_available", lambda: False)
    eval_launched: list[str] = []

    def _fake_eval(cmd: list[str], check: bool = True) -> SimpleNamespace:
        eval_id = cmd[cmd.index("--id") + 1]
        eval_launched.append(eval_id)
        _write_complete_eval(next(e for e in manifest["evaluation_runs"] if e["eval_id"] == eval_id))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_scheduler.subprocess, "run", _fake_eval)

    run_scheduler.main(["--config", str(cfg_path), "--execute", "--eval-only"])
    assert eval_launched == [by_cond["A"]["eval_id"], by_cond["C"]["eval_id"]]
