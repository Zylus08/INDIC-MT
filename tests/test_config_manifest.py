"""Tests for configuration loading and programmatic manifest generation."""

from __future__ import annotations

from pathlib import Path

from src.utils.config import load_config
from src.utils.manifest import generate_experiment_manifest


def test_pilot_and_full_configs() -> None:
    pilot = load_config("configs/pilot.yaml")
    full = load_config("configs/full.yaml")

    assert pilot.name == "pilot"
    assert pilot.data.sample_size == 20_000
    assert full.name == "full"
    assert full.data.sample_size == 100_000
    assert pilot.data.languages == ["hi", "ta", "bn"]
    assert pilot.tokenizer.vocab_sizes == [8000, 16000]


def test_manifest_counts_and_checkpoint_reuse() -> None:
    cfg = load_config("configs/full.yaml")
    manifest = generate_experiment_manifest(cfg)

    assert manifest["num_training_runs"] == 12
    assert manifest["num_evaluation_runs"] == 24

    eval_by_id = {r["eval_id"]: r for r in manifest["evaluation_runs"]}
    for lang in ("hi", "ta", "bn"):
        for v in (8000, 16000):
            a = eval_by_id[f"full_{lang}_v{v}_condA_s42"]
            c = eval_by_id[f"full_{lang}_v{v}_condC_s42"]
            b = eval_by_id[f"full_{lang}_v{v}_condB_s42"]
            d = eval_by_id[f"full_{lang}_v{v}_condD_s42"]
            assert a["train_run_id"] == c["train_run_id"]
            assert a["checkpoint_path"] == c["checkpoint_path"]
            assert b["train_run_id"] == d["train_run_id"]
            assert b["checkpoint_path"] == d["checkpoint_path"]
            assert a["train_run_id"] != b["train_run_id"]
