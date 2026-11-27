"""Unit tests for visualization and reporting utilities in src.analysis.visualize."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.analysis.visualize import (
    generate_experiment_summary,
    generate_translation_examples_table,
    plot_fertility_comparison,
    plot_loss_curves,
    plot_metric_comparison,
    plot_robustness_comparison,
)


def _assert_valid_png(path: Path) -> None:
    assert path.is_file(), f"Expected PNG file at {path}"
    data = path.read_bytes()
    assert len(data) > 100, f"PNG file {path} is unexpectedly small ({len(data)} bytes)"
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"File {path} does not have PNG signature"


def test_plot_loss_curves(tmp_path: Path) -> None:
    logs = {
        "hi_v8000_canonical": pd.DataFrame(
            {
                "step": [50, 100, 150, 200],
                "train_loss": [6.5, 5.2, 4.4, 3.9],
                "val_loss": [None, 5.4, None, 4.1],
            }
        ),
        "hi_v8000_bpe_dropout": [
            {"step": 50, "loss": 6.7, "val_loss": None},
            {"step": 100, "loss": 5.5, "val_loss": 5.6},
            {"step": 150, "loss": 4.6, "val_loss": None},
            {"step": 200, "loss": 4.0, "val_loss": 4.2},
        ],
    }
    out = plot_loss_curves(logs, tmp_path / "loss_curves.png")
    _assert_valid_png(out)


def test_plot_metric_comparison_bleu_and_chrfpp(tmp_path: Path) -> None:
    rows = []
    for vocab in (8000, 16000):
        for lang in ("hi", "ta", "bn"):
            for idx, cond in enumerate(("A", "B", "C", "D")):
                rows.append(
                    {
                        "language": lang,
                        "vocab_size": vocab,
                        "condition": cond,
                        "bleu": 15.0 + idx,
                        "chrfpp": 40.0 + idx * 1.5,
                    }
                )
    df = pd.DataFrame(rows)

    bleu_out = plot_metric_comparison(df, "bleu", tmp_path / "bleu_comparison.png")
    chrf_out = plot_metric_comparison(df, "chrfpp", tmp_path / "chrfpp_comparison.png")
    _assert_valid_png(bleu_out)
    _assert_valid_png(chrf_out)


def test_plot_fertility_comparison_tidy_and_wide(tmp_path: Path) -> None:
    tidy_df = pd.DataFrame(
        [
            {"language": "hi", "vocab_size": 8000, "mode": "canonical", "fertility": 1.45},
            {"language": "hi", "vocab_size": 8000, "mode": "bpe_dropout", "fertility": 1.68},
            {"language": "hi", "vocab_size": 8000, "mode": "perturbed", "fertility": 1.70},
            {"language": "ta", "vocab_size": 8000, "mode": "canonical", "fertility": 1.82},
            {"language": "ta", "vocab_size": 8000, "mode": "bpe_dropout", "fertility": 2.10},
            {"language": "ta", "vocab_size": 8000, "mode": "perturbed", "fertility": 2.12},
        ]
    )
    tidy_out = plot_fertility_comparison(tidy_df, tmp_path / "fertility_tidy.png")
    _assert_valid_png(tidy_out)

    wide_df = pd.DataFrame(
        [
            {
                "language": "bn",
                "vocab_size": 16000,
                "canonical": 1.50,
                "bpe_dropout": 1.74,
                "perturbed": 1.76,
            }
        ]
    )
    wide_out = plot_fertility_comparison(wide_df, tmp_path / "fertility_wide.png")
    _assert_valid_png(wide_out)


def test_plot_robustness_comparison(tmp_path: Path) -> None:
    robustness_df = pd.DataFrame(
        [
            {"language": "hi", "vocab_size": 8000, "loss_ac": 2.4, "loss_bd": 0.9, "gain": 1.5},
            {"language": "ta", "vocab_size": 8000, "loss_ac": 3.1, "loss_bd": 1.2, "gain": 1.9},
            {"language": "bn", "vocab_size": 16000, "loss_ac": 2.8, "loss_bd": 1.0, "gain": 1.8},
        ]
    )
    out = plot_robustness_comparison(robustness_df, tmp_path / "robustness.png")
    _assert_valid_png(out)


def test_generate_translation_examples_table(tmp_path: Path) -> None:
    predictions_by_cond = {
        "A": [
            {
                "source": "Hello | world",
                "reference": "नमस्ते दुनिया",
                "prediction": "नमस्ते संसार",
            },
            {
                "source": "Good morning",
                "reference": "सुप्रभात",
                "prediction": "शुभ प्रभात",
            },
        ],
        "B": [
            {"source": "Hello | world", "reference": "नमस्ते दुनिया", "prediction": "नमस्ते दुनिया"},
            {"source": "Good morning", "reference": "सुप्रभात", "prediction": "सुप्रभात"},
        ],
        "C": [
            {"source": "Hello | world", "reference": "नमस्ते दुनिया", "prediction": "नमस्ते विश्व"},
            {"source": "Good morning", "reference": "सुप्रभात", "prediction": "अच्छी सुबह"},
        ],
        "D": [
            {"source": "Hello | world", "reference": "नमस्ते दुनिया", "prediction": "नमस्ते दुनिया"},
            {"source": "Good morning", "reference": "सुप्रभात", "prediction": "सुप्रभात"},
        ],
    }

    out = generate_translation_examples_table(
        predictions_by_cond,
        indices=[0, 1],
        output_path=tmp_path / "examples.md",
    )
    content = out.read_text(encoding="utf-8")
    assert "| Index | Source (EN) | Reference | Cond A | Cond B | Cond C | Cond D |" in content
    assert "Hello \\| world" in content
    assert "नमस्ते दुनिया" in content
    assert "| 1 | Good morning |" in content


def test_generate_experiment_summary_no_fabrication(tmp_path: Path) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    ckpt_done = tmp_path / "checkpoints" / "pilot_hi_v8000_canonical_s42"
    ckpt_done.mkdir(parents=True)
    (ckpt_done / "best.pt").write_bytes(b"stub")

    (metrics_dir / "pilot_hi_v8000_condA_s42.json").write_text(
        json.dumps({"bleu": 18.42, "chrfpp": 46.15}),
        encoding="utf-8",
    )

    manifest = {
        "experiment_name": "pilot",
        "training_runs": [
            {
                "run_id": "pilot_hi_v8000_canonical_s42",
                "checkpoint_dir": str(ckpt_done),
            },
            {
                "run_id": "pilot_hi_v8000_bpe_dropout_s42",
                "checkpoint_dir": str(tmp_path / "checkpoints" / "missing"),
            },
        ],
        "evaluation_runs": [
            {
                "eval_id": "pilot_hi_v8000_condA_s42",
                "language": "hi",
                "vocab_size": 8000,
                "condition": "A",
            },
            {
                "eval_id": "pilot_hi_v8000_condB_s42",
                "language": "hi",
                "vocab_size": 8000,
                "condition": "B",
            },
        ],
    }

    out = generate_experiment_summary(manifest, metrics_dir, tmp_path / "summary.md")
    text = out.read_text(encoding="utf-8")
    assert "Training runs**: 1 / 2 completed" in text
    assert "Evaluation runs**: 1 / 2 completed" in text
    assert "| pilot_hi_v8000_condA_s42 | hi | 8000 | A | completed | 18.42 | 46.15 |" in text
    assert "| pilot_hi_v8000_condB_s42 | hi | 8000 | B | pending | — | — |" in text
