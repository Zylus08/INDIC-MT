"""End-to-end integration test suite for the INDIC-MT pipeline.

Exercises the full workflow on synthetic Hindi (``hi``) data inside ``tmp_path``:
1. Synthetic Samanantar + FLORES-200 JSONL creation and ``preprocess_samanantar``.
2. Shared BPE tokenizer training (``train_bpe_tokenizer``) and ``SubwordTokenizer``.
3. ``Seq2SeqTransformer`` + ``Trainer`` for canonical (``dropout_p=0.0``) and
   BPE-dropout (``dropout_p=0.1``), verifying ``best.pt``, ``last.pt``, and
   ``train_log.jsonl``.
4. ``scripts/run_scheduler.py`` dry-run and completion accounting.
5. Statistical analysis (``compute_condition_comparisons``) and reporting
   (``generate_experiment_summary``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest
import torch

from src.analysis.stats import compute_condition_comparisons, compute_grouped_comparisons
from src.analysis.visualize import generate_experiment_summary
from src.data.dataset import ParallelTextDataset, load_flores_split
from src.data.preprocess import preprocess_samanantar
from src.models.transformer import Seq2SeqTransformer
from src.tokenization.bpe_tokenizer import SubwordTokenizer, train_bpe_tokenizer
from src.training.trainer import Trainer, verify_matched_optimization_budget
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

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _build_synthetic_corpora(base_dir: Path) -> tuple[Path, Path, Path]:
    """Create synthetic Samanantar raw JSONL and FLORES dev/devtest JSONL for Hindi."""
    # Non-NFC Devanagari character: U+0958 (क़) -> NFC U+0915 (क) + U+093C (़)
    nfd_qa = "\u0958"
    nfc_qa = unicodedata.normalize("NFC", nfd_qa)
    assert nfd_qa != nfc_qa

    flores_dev_rows = [
        {"src": "The sun rises in the east.", "tgt": "सूरज पूरब में उगता है।"},
        {"src": "Water is essential for life.", "tgt": "जीवन के लिए पानी आवश्यक है।"},
        {"src": "Books open doors to knowledge.", "tgt": "किताबें ज्ञान के द्वार खोलती हैं।"},
        {"src": "Mountains stand tall and quiet.", "tgt": "पहाड़ ऊंचे और शांत खड़े हैं।"},
    ]
    flores_devtest_rows = [
        {"src": "Rain cools the warm earth.", "tgt": "बारिश गर्म धरती को ठंडा करती है।"},
        {"src": "Children play in the garden.", "tgt": "बच्चे बगीचे में खेलते हैं।"},
        {"src": "Music brings people together.", "tgt": "संगीत लोगों को एक साथ लाता है।"},
        {"src": "Stars shine in the night sky.", "tgt": "तारे रात के आकाश में चमकते हैं।"},
    ]

    # Raw Samanantar-like pool with:
    # - NFD input that normalizes to NFC
    # - Exact duplicate pair
    # - Too-short pair (filtered by min_chars=3)
    # - Bad length-ratio pair (filtered by max_length_ratio=3.0)
    # - Contaminated pair matching FLORES dev/devtest
    # - 12 clean, valid pairs
    clean_pairs = [
        {"src": f"A {nfd_qa}alam writes clearly.", "tgt": f"एक {nfd_qa}लम साफ लिखती है।"},
        {"src": "The river flows toward the sea.", "tgt": "नदी समुद्र की ओर बहती है।"},
        {"src": "Morning air feels fresh today.", "tgt": "आज सुबह की हवा ताजा लगती है।"},
        {"src": "Farmers harvest grain in autumn.", "tgt": "किसान शरद ऋतु में अनाज काटते हैं।"},
        {"src": "Trains connect distant cities fast.", "tgt": "ट्रेनें दूर के शहरों को तेजी से जोड़ती हैं।"},
        {"src": "The teacher explains every lesson.", "tgt": "शिक्षक हर पाठ को समझाते हैं।"},
        {"src": "Birds sing near the green trees.", "tgt": "पक्षी हरे पेड़ों के पास गाते हैं।"},
        {"src": "Fresh fruit grows in this valley.", "tgt": "इस घाटी में ताजे फल उगते हैं।"},
        {"src": "Students study science and math.", "tgt": "छात्र विज्ञान और गणित पढ़ते हैं।"},
        {"src": "Wind moves the clouds across sky.", "tgt": "हवा आकाश में बादलों को चलाती है।"},
        {"src": "A small boat crossed the lake.", "tgt": "एक छोटी नाव ने झील पार की।"},
        {"src": "Lanterns glow along the old street.", "tgt": "पुरानी गली में लालटेन चमकती हैं।"},
    ]
    raw_rows = [
        *clean_pairs,
        # Exact duplicate of first clean pair (after NFC normalization)
        {"src": f"A {nfc_qa}alam writes clearly.", "tgt": f"एक {nfc_qa}लम साफ लिखती है।"},
        # Too short (min_chars=3)
        {"src": "Hi", "tgt": "नमस्ते"},
        # Extreme word-length ratio (> 3.0)
        {"src": "One", "tgt": "यह एक बहुत लंबा वाक्य है जो अनुपात से बाहर है"},
        # Contaminated with FLORES dev
        flores_dev_rows[0],
        # Contaminated with FLORES devtest
        flores_devtest_rows[0],
    ]

    raw_path = _write_jsonl(base_dir / "raw" / "samanantar" / "hi.jsonl", raw_rows)
    dev_path = _write_jsonl(base_dir / "raw" / "flores200" / "dev_hi.jsonl", flores_dev_rows)
    devtest_path = _write_jsonl(
        base_dir / "raw" / "flores200" / "devtest_hi.jsonl", flores_devtest_rows
    )
    return raw_path, dev_path, devtest_path


def _encode_pairs(
    pairs: list[tuple[str, str]],
    tok: SubwordTokenizer,
    dropout_p: float,
    seed: int | None,
    max_seq_len: int,
) -> list[tuple[list[int], list[int]]]:
    encoded: list[tuple[list[int], list[int]]] = []
    for idx, (src, tgt) in enumerate(pairs):
        pair_seed = None if seed is None else seed + idx
        src_ids = tok.encode(src, dropout_p=dropout_p, seed=pair_seed)[: max_seq_len - 2]
        tgt_ids = tok.encode(tgt, dropout_p=dropout_p, seed=pair_seed)[: max_seq_len - 2]
        encoded.append(([tok.bos_id, *src_ids, tok.eos_id], [tok.bos_id, *tgt_ids, tok.eos_id]))
    return encoded


def test_full_synthetic_pipeline_e2e(tmp_path: Path) -> None:
    """Exercise preprocessing -> BPE -> training -> scheduler -> stats -> summary."""
    raw_path, dev_path, devtest_path = _build_synthetic_corpora(tmp_path)

    # 1. Preprocessing (NFC, dedup, length filter, contamination removal, seed=42)
    data_cfg = DataConfig(
        languages=["hi"],
        sample_size=10,
        seed=42,
        normalization="NFC",
        min_chars=3,
        max_chars=512,
        min_words=1,
        max_words=100,
        max_length_ratio=3.0,
        deduplicate=True,
        raw_dir=str(tmp_path / "raw"),
        processed_dir=str(tmp_path / "processed"),
    )
    proc_dir_a = tmp_path / "processed" / "e2e" / "hi"
    manifest_a = preprocess_samanantar(
        raw_jsonl_path=raw_path,
        out_dir=proc_dir_a,
        lang="hi",
        cfg=data_cfg,
        flores_dev_path=dev_path,
        flores_devtest_path=devtest_path,
    )
    assert manifest_a["raw_count"] == 17
    assert manifest_a["after_norm_dedup"] == 16  # 1 NFC duplicate removed
    assert manifest_a["after_length_filter"] == 14  # 2 length-filter failures removed
    assert manifest_a["contamination_removed"] == 2  # dev + devtest removed
    assert manifest_a["sampled_count"] == 10
    assert manifest_a["seed"] == 42

    # Verify deterministic sampling with seed=42
    proc_dir_b = tmp_path / "processed_repeat" / "e2e" / "hi"
    preprocess_samanantar(
        raw_jsonl_path=raw_path,
        out_dir=proc_dir_b,
        lang="hi",
        cfg=data_cfg,
        flores_dev_path=dev_path,
        flores_devtest_path=devtest_path,
    )
    assert (proc_dir_a / "train.jsonl").read_text(encoding="utf-8") == (
        proc_dir_b / "train.jsonl"
    ).read_text(encoding="utf-8")

    # Verify NFC normalization on stored train.jsonl
    train_ds = ParallelTextDataset(proc_dir_a / "train.jsonl")
    assert len(train_ds) == 10
    for src, tgt in train_ds:
        assert src == unicodedata.normalize("NFC", src)
        assert tgt == unicodedata.normalize("NFC", tgt)

    # 2. Train shared BPE tokenizer
    vocab_size = 128
    tok_cfg = TokenizerConfig(
        vocab_sizes=[vocab_size],
        dropout_p=0.1,
        perturbation_seed=42,
        min_frequency=1,
        output_dir=str(tmp_path / "tokenizers"),
    )
    tok_dir = tmp_path / "tokenizers" / "e2e" / "hi" / f"v{vocab_size}"
    all_texts = [s for s, _ in train_ds] + [t for _, t in train_ds]
    train_bpe_tokenizer(all_texts, vocab_size=vocab_size, output_dir=tok_dir, cfg=tok_cfg)

    for fname in ("vocab.json", "merges.txt", "tokenizer.json", "meta.json"):
        assert (tok_dir / fname).is_file()

    tok = SubwordTokenizer.from_dir(tok_dir)
    sample_hi = "एक क़लम साफ लिखती है।"
    canon_ids = tok.encode(sample_hi, dropout_p=0.0)
    assert tok.decode(canon_ids, skip_special_tokens=True) == sample_hi
    drop_ids_1 = tok.encode(sample_hi, dropout_p=0.1, seed=42)
    drop_ids_2 = tok.encode(sample_hi, dropout_p=0.1, seed=42)
    assert drop_ids_1 == drop_ids_2
    assert unicodedata.normalize("NFC", tok.decode(drop_ids_1, skip_special_tokens=True)) == sample_hi

    # 3. Build ExperimentConfig and run Trainer for canonical & bpe_dropout
    model_cfg = ModelConfig(
        d_model=32,
        nhead=2,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_seq_len=64,
    )
    train_cfg = TrainingConfig(
        seed=42,
        max_steps=4,
        batch_tokens=256,
        max_batch_sentences=4,
        lr=1e-3,
        warmup_steps=1,
        eval_every_steps=2,
        save_every_steps=2,
        log_every_steps=2,
        mixed_precision="no",
        num_workers=0,
        checkpoint_dir=str(tmp_path / "checkpoints"),
    )
    eval_cfg = EvaluationConfig(
        beam_width=2,
        max_decode_len=32,
        batch_size=2,
        predictions_dir=str(tmp_path / "predictions"),
        metrics_dir=str(tmp_path / "metrics"),
    )
    exp_cfg = ExperimentConfig(
        name="e2e",
        data=data_cfg,
        tokenizer=tok_cfg,
        model=model_cfg,
        training=train_cfg,
        evaluation=eval_cfg,
        manifests_dir=str(tmp_path / "manifests"),
        figures_dir=str(tmp_path / "figures"),
    )
    verify_matched_optimization_budget(exp_cfg, exp_cfg)

    cfg_path = tmp_path / "e2e.yaml"
    save_config(exp_cfg, cfg_path)
    exp_manifest = generate_experiment_manifest(exp_cfg)
    assert exp_manifest["num_training_runs"] == 2
    assert exp_manifest["num_evaluation_runs"] == 4

    # 4a. Scheduler dry-run before training completes
    sub_env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    dry_before = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_scheduler.py"), "--config", str(cfg_path)],
        cwd=str(REPO_ROOT),
        env=sub_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Training 0/2 complete" in dry_before.stdout
    assert "Evaluation 0/4 complete" in dry_before.stdout
    assert "Dry-run mode" in dry_before.stdout

    # Train both manifest training runs (canonical & bpe_dropout)
    raw_train = list(train_ds)
    with open(dev_path, "r", encoding="utf-8") as f:
        raw_val = [(json.loads(line)["src"], json.loads(line)["tgt"]) for line in f if line.strip()]
    val_encoded = _encode_pairs(raw_val, tok, dropout_p=0.0, seed=None, max_seq_len=model_cfg.max_seq_len)

    for tr_spec in exp_manifest["training_runs"]:
        dropout_p = float(tr_spec["dropout_p"])
        train_encoded = _encode_pairs(
            raw_train,
            tok,
            dropout_p=dropout_p,
            seed=42 if dropout_p > 0.0 else None,
            max_seq_len=model_cfg.max_seq_len,
        )
        model = Seq2SeqTransformer(
            src_vocab_size=tok.vocab_size,
            tgt_vocab_size=tok.vocab_size,
            config=model_cfg,
        )
        trainer = Trainer(
            model=model,
            cfg=exp_cfg,
            train_pairs=train_encoded,
            val_pairs=val_encoded,
            pad_id=tok.pad_id,
            checkpoint_dir=tr_spec["checkpoint_dir"],
            device="cpu",
            run_metadata={"run_id": tr_spec["run_id"], "dropout_p": dropout_p},
        )
        result = trainer.train()
        assert result["final_step"] == 4

        ckpt_dir = Path(tr_spec["checkpoint_dir"])
        assert (ckpt_dir / "best.pt").is_file()
        assert (ckpt_dir / "last.pt").is_file()
        log_path = ckpt_dir / "train_log.jsonl"
        assert log_path.is_file()
        log_records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert any(r["event"] == "train" and r["step"] == 4 for r in log_records)
        assert any(r["event"] == "val" for r in log_records)

    # 5. Populate synthetic evaluation metrics/predictions for conditions A-D
    synthetic_scores = {
        "A": (18.5, 42.0),
        "B": (19.2, 43.1),
        "C": (14.0, 36.5),
        "D": (17.8, 41.2),
    }
    eval_records: list[dict] = []
    for ev_spec in exp_manifest["evaluation_runs"]:
        cond = ev_spec["condition"]
        bleu, chrf = synthetic_scores[cond]
        _write_jsonl(
            Path(ev_spec["prediction_path"]),
            [{"id": 0, "src": "test", "ref": "ref", "hyp": "hyp"}],
        )
        metric_payload = {
            "eval_id": ev_spec["eval_id"],
            "language": ev_spec["language"],
            "vocab_size": ev_spec["vocab_size"],
            "condition": cond,
            "bleu": bleu,
            "chrfpp": chrf,
        }
        Path(ev_spec["metrics_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(ev_spec["metrics_path"]).write_text(json.dumps(metric_payload), encoding="utf-8")
        eval_records.append(metric_payload)

    # 4b. Scheduler dry-run after completion
    dry_after = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_scheduler.py"), "--config", str(cfg_path)],
        cwd=str(REPO_ROOT),
        env=sub_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Training 2/2 complete" in dry_after.stdout
    assert "Evaluation 4/4 complete" in dry_after.stdout

    # 5b. Statistical analysis
    comparisons = compute_condition_comparisons({k: v[0] for k, v in synthetic_scores.items()})
    assert comparisons["training_effect"] == pytest.approx(19.2 - 18.5)
    assert comparisons["canonical_robustness_loss"] == pytest.approx(18.5 - 14.0)
    assert comparisons["stochastic_robustness_loss"] == pytest.approx(19.2 - 17.8)
    assert comparisons["robustness_gain"] == pytest.approx((18.5 - 14.0) - (19.2 - 17.8))

    grouped = compute_grouped_comparisons(
        eval_records, metric="bleu", languages=["hi"], vocab_sizes=[vocab_size]
    )
    assert grouped["by_language"]["hi"]["comparisons"]["robustness_gain"] == pytest.approx(
        comparisons["robustness_gain"]
    )

    # 5c. Visualization / Experiment Summary
    summary_path = generate_experiment_summary(
        manifest=exp_manifest,
        metrics_dir=eval_cfg.metrics_dir,
        output_path=tmp_path / "figures" / "summary.md",
    )
    summary_text = summary_path.read_text(encoding="utf-8")
    assert "Training runs**: 2 / 2 completed" in summary_text
    assert "Evaluation runs**: 4 / 4 completed" in summary_text
    assert "18.50" in summary_text
    assert "41.20" in summary_text


def test_evaluate_condition_e2e_if_sacrebleu_installed(tmp_path: Path) -> None:
    """Run real evaluate_condition with beam search when sacrebleu is available."""
    pytest.importorskip("sacrebleu")
    from src.evaluation.evaluate import evaluate_condition

    raw_path, dev_path, devtest_path = _build_synthetic_corpora(tmp_path)
    data_cfg = DataConfig(languages=["hi"], sample_size=8, seed=42)
    proc_dir = tmp_path / "processed" / "hi"
    preprocess_samanantar(
        raw_path, proc_dir, "hi", data_cfg, flores_dev_path=dev_path, flores_devtest_path=devtest_path
    )
    ds = ParallelTextDataset(proc_dir / "train.jsonl")
    tok_dir = tmp_path / "tok"
    train_bpe_tokenizer(
        [s for s, _ in ds] + [t for _, t in ds],
        vocab_size=128,
        output_dir=tok_dir,
        cfg=TokenizerConfig(vocab_sizes=[128], min_frequency=1),
    )
    tok = SubwordTokenizer.from_dir(tok_dir)
    model_cfg = ModelConfig(d_model=32, nhead=2, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=64, max_seq_len=64)
    model = Seq2SeqTransformer(src_vocab_size=tok.vocab_size, tgt_vocab_size=tok.vocab_size, config=model_cfg)
    eval_cfg = EvaluationConfig(beam_width=2, max_decode_len=16, batch_size=2)

    test_pairs = [(s, t) for s, t in list(ds)[:2]]
    summary, preds = evaluate_condition(
        model=model,
        tokenizer=tok,
        test_pairs=test_pairs,
        infer_mode="perturbed",
        eval_cfg=eval_cfg,
        dropout_p=0.1,
        perturbation_seed=42,
        device="cpu",
        prediction_path=tmp_path / "preds.jsonl",
        metrics_path=tmp_path / "metrics.json",
        eval_id="test_e2e_eval",
    )
    assert len(preds) == 2
    assert "bleu" in summary and "chrfpp" in summary
    assert (tmp_path / "preds.jsonl").is_file()
    assert (tmp_path / "metrics.json").is_file()


def test_load_flores_split_acquire_layout(tmp_path: Path) -> None:
    """Verify that acquire.py's dev_{lang}.jsonl layout is supported by load_flores_split."""
    flores_dir = tmp_path / "flores200"
    _write_jsonl(flores_dir / "dev_hi.jsonl", [{"src": "Hello", "tgt": "नमस्ते"}])
    rows = load_flores_split(flores_dir, "dev", "hi")
    assert len(rows) == 1
