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
    torch.save({"step": max_steps, "model": {}}, ckpt_dir / "last.pt")
    if include_best:
        torch.save({"step": max_steps, "model": {}}, ckpt_dir / "best.pt")
    with open(ckpt_dir / "train_log.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"event": "train", "step": max_steps, "loss": 1.0}) + "\n")
        f.write(json.dumps({"event": "val", "step": max_steps, "val_loss": 1.0}) + "\n")


def _write_complete_eval(eval_spec: dict) -> None:
    pred_path = Path(eval_spec["prediction_path"])
    met_path = Path(eval_spec["metrics_path"])
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    met_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path.write_text(
        json.dumps({"id": 0, "src": "hello", "ref": "नमस्ते", "hyp": "ok"}) + "\n",
        encoding="utf-8",
    )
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
    torch.save({"step": 6, "model": {}}, ckpt_dir / "last.pt")
    torch.save({"step": 6, "model": {}}, ckpt_dir / "best.pt")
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
    torch.save({"step": 10, "model": {}}, ckpt_dir / "best.pt")
    assert run_scheduler.is_training_complete(run_spec, max_steps=10)

    # Eval completion checks
    pred_path = tmp_path / "preds.jsonl"
    met_path = tmp_path / "metrics.json"
    eval_spec = {"prediction_path": str(pred_path), "metrics_path": str(met_path)}

    assert not run_scheduler.is_eval_complete(eval_spec)

    pred_path.write_text('{"id": 0, "src": "s", "ref": "r", "hyp": "h"}\n', encoding="utf-8")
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


def test_order_train_first_vs_eval_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, cfg_path = _make_test_config(tmp_path, max_steps=4)
    manifest = generate_experiment_manifest(cfg)
    train_runs = manifest["training_runs"]
    eval_runs = manifest["evaluation_runs"]
    by_cond = {e["condition"]: e for e in eval_runs}

    # Complete only canonical training (reused by eval A & C); bpe_dropout is pending
    canonical_train = next(r for r in train_runs if r["train_mode"] == "canonical")
    bpe_train = next(r for r in train_runs if r["train_mode"] == "bpe_dropout")
    _write_complete_train(canonical_train, max_steps=4)

    monkeypatch.setattr(run_scheduler.torch.cuda, "is_available", lambda: False)
    launched_eval_first: list[tuple[str, str]] = []

    def _fake_run_eval_first(cmd: list[str], check: bool = True) -> SimpleNamespace:
        mode = cmd[cmd.index("--mode") + 1]
        run_id = cmd[cmd.index("--id") + 1]
        launched_eval_first.append((mode, run_id))
        if mode == "train":
            spec = next(r for r in train_runs if r["run_id"] == run_id)
            _write_complete_train(spec, cfg.training.max_steps)
        else:
            spec = next(e for e in eval_runs if e["eval_id"] == run_id)
            _write_complete_eval(spec)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_scheduler.subprocess, "run", _fake_run_eval_first)

    run_scheduler.main(
        ["--config", str(cfg_path), "--execute", "--allow-cpu", "--order", "eval-first"]
    )
    assert launched_eval_first == [
        ("eval", by_cond["A"]["eval_id"]),
        ("eval", by_cond["C"]["eval_id"]),
        ("train", bpe_train["run_id"]),
        ("eval", by_cond["B"]["eval_id"]),
        ("eval", by_cond["D"]["eval_id"]),
    ]

    # Reset evals and bpe_dropout training to verify train-first order
    for e in eval_runs:
        Path(e["prediction_path"]).unlink(missing_ok=True)
        Path(e["metrics_path"]).unlink(missing_ok=True)
    for p in Path(bpe_train["checkpoint_dir"]).glob("*"):
        p.unlink()

    launched_train_first: list[tuple[str, str]] = []

    def _fake_run_train_first(cmd: list[str], check: bool = True) -> SimpleNamespace:
        mode = cmd[cmd.index("--mode") + 1]
        run_id = cmd[cmd.index("--id") + 1]
        launched_train_first.append((mode, run_id))
        if mode == "train":
            spec = next(r for r in train_runs if r["run_id"] == run_id)
            _write_complete_train(spec, cfg.training.max_steps)
        else:
            spec = next(e for e in eval_runs if e["eval_id"] == run_id)
            _write_complete_eval(spec)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_scheduler.subprocess, "run", _fake_run_train_first)

    run_scheduler.main(
        ["--config", str(cfg_path), "--execute", "--allow-cpu", "--order", "train-first"]
    )
    assert launched_train_first[0] == ("train", bpe_train["run_id"])
    assert [m for m, _ in launched_train_first] == ["train", "eval", "eval", "eval", "eval"]


def test_vocab_sizes_and_languages_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, _ = _make_test_config(tmp_path, max_steps=4)
    cfg.data.languages = ["hi", "ta"]
    cfg.tokenizer.vocab_sizes = [8000, 16000]
    cfg_path = tmp_path / "multi_filter.yaml"
    save_config(cfg, cfg_path)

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

    run_scheduler.main(
        [
            "--config",
            str(cfg_path),
            "--execute",
            "--allow-cpu",
            "--languages",
            "ta",
            "--vocab-sizes",
            "16000",
        ]
    )
    assert len(launched) == 6  # 2 train runs + 4 eval runs for ta_v16000
    assert all("_ta_v16000_" in run_id for _, run_id in launched)


def test_eta_and_token_accounting(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg, cfg_path = _make_test_config(tmp_path, max_steps=10)
    cfg.training.batch_tokens = 100
    cfg.training.grad_accum_steps = 2
    save_config(cfg, cfg_path)

    manifest = generate_experiment_manifest(cfg)
    train_runs = manifest["training_runs"]

    # Run 0: train_log.jsonl has step=4 (no explicit tokens -> 4 * 100 * 2 = 800)
    ckpt0 = Path(train_runs[0]["checkpoint_dir"])
    ckpt0.mkdir(parents=True, exist_ok=True)
    (ckpt0 / "train_log.jsonl").write_text(
        json.dumps({"event": "train", "step": 4, "loss": 1.5}) + "\n",
        encoding="utf-8",
    )

    # Run 1: last.pt has step=6 and explicit actual_tokens=1500
    ckpt1 = Path(train_runs[1]["checkpoint_dir"])
    ckpt1.mkdir(parents=True, exist_ok=True)
    torch.save({"step": 6, "actual_tokens": 1500}, ckpt1 / "last.pt")

    # Test pilot_qualification.json throughput source
    manifests_dir = Path(cfg.manifests_dir)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    qual_path = manifests_dir / "pilot_qualification.json"
    qual_path.write_text(
        json.dumps(
            {
                "throughput": {"mean_tokens_per_sec": 5000.0},
                "evaluation_throughput_flores_dev_100": {"est_full_devtest_1012_sec": 3600.0},
            }
        ),
        encoding="utf-8",
    )

    run_scheduler.main(["--config", str(cfg_path)])
    out_qual = capsys.readouterr().out
    assert "actual_steps=10/20" in out_qual
    assert "actual_tokens=2,300" in out_qual
    assert "from pilot_qualification.json" in out_qual
    assert "throughput=5000.0 tok/s" in out_qual
    assert "eval ~4.00h" in out_qual

    # Remove pilot_qualification.json and test gpu_benchmark.json throughput source
    qual_path.unlink()
    bench_path = manifests_dir / "gpu_benchmark.json"
    bench_path.write_text(
        json.dumps(
            {
                "throughput_results": [
                    {"precision": "fp32", "token_budget": 100, "status": "ok", "tokens_per_sec": 2500.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    run_scheduler.main(["--config", str(cfg_path)])
    out_bench = capsys.readouterr().out
    assert "from gpu_benchmark.json" in out_bench
    assert "throughput=2500.0 tok/s" in out_bench


def test_pilot_vs_full_isolation_checks(tmp_path: Path) -> None:
    full_cfg, _ = _make_test_config(tmp_path, max_steps=4)
    full_cfg.name = "full"
    full_manifest = generate_experiment_manifest(full_cfg)

    # Valid full manifest passes
    run_scheduler.validate_experiment_isolation(
        full_cfg, full_manifest["training_runs"], full_manifest["evaluation_runs"]
    )

    # Contaminated run_id
    bad_train = [dict(full_manifest["training_runs"][0])]
    bad_train[0]["run_id"] = "pilot_hi_v8000_canonical_s42"
    with pytest.raises(ValueError, match="Isolation violation"):
        run_scheduler.validate_experiment_isolation(full_cfg, bad_train, [])

    # Contaminated checkpoint_dir
    bad_ckpt = [dict(full_manifest["training_runs"][0])]
    bad_ckpt[0]["checkpoint_dir"] = str(Path(full_cfg.training.checkpoint_dir) / "pilot_hi_v8000_canonical_s42")
    with pytest.raises(ValueError, match="Isolation violation"):
        run_scheduler.validate_experiment_isolation(full_cfg, bad_ckpt, [])

    # Contaminated tokenizer_dir
    bad_tok = [dict(full_manifest["training_runs"][0])]
    bad_tok[0]["tokenizer_dir"] = str(Path(full_cfg.tokenizer.output_dir) / "pilot" / "hi" / "v8000")
    with pytest.raises(ValueError, match="Isolation violation"):
        run_scheduler.validate_experiment_isolation(full_cfg, bad_tok, [])

    # Contaminated eval checkpoint_path
    bad_eval = [dict(full_manifest["evaluation_runs"][0])]
    bad_eval[0]["checkpoint_path"] = str(
        Path(full_cfg.training.checkpoint_dir) / "pilot_hi_v8000_canonical_s42" / "best.pt"
    )
    with pytest.raises(ValueError, match="Isolation violation"):
        run_scheduler.validate_experiment_isolation(full_cfg, [], bad_eval)

    # Contaminated pilot referencing full
    pilot_cfg, _ = _make_test_config(tmp_path, max_steps=4)
    pilot_cfg.name = "pilot"
    pilot_manifest = generate_experiment_manifest(pilot_cfg)
    bad_pilot_data = [dict(pilot_manifest["training_runs"][0])]
    bad_pilot_data[0]["data_dir"] = str(Path(pilot_cfg.data.processed_dir) / "full" / "hi")
    with pytest.raises(ValueError, match="Isolation violation"):
        run_scheduler.validate_experiment_isolation(pilot_cfg, bad_pilot_data, [])

