"""Programmatic experiment manifest generator.

Generates the 12 training runs (3 languages x 2 vocab sizes x 2 train modes)
and 24 evaluation runs (3 languages x 2 vocab sizes x 4 conditions A-D),
reusing trained checkpoints between A/C and B/D.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.utils.config import (
    CONDITION_MATRIX,
    LANGUAGE_METADATA,
    ConditionCode,
    ExperimentConfig,
)


@dataclass
class TrainingRunSpec:
    run_id: str
    experiment_name: str
    language: str
    language_name: str
    vocab_size: int
    train_mode: str
    dropout_p: float
    seed: int
    tokenizer_dir: str
    checkpoint_dir: str
    data_dir: str


@dataclass
class EvaluationRunSpec:
    eval_id: str
    experiment_name: str
    language: str
    language_name: str
    vocab_size: int
    condition: ConditionCode
    train_mode: str
    infer_mode: str
    train_run_id: str
    dropout_p: float
    perturbation_seed: int
    tokenizer_dir: str
    checkpoint_path: str
    prediction_path: str
    metrics_path: str


def generate_experiment_manifest(cfg: ExperimentConfig) -> dict[str, Any]:
    """Generate all training and evaluation specs from an ExperimentConfig."""
    training_runs: list[TrainingRunSpec] = []
    evaluation_runs: list[EvaluationRunSpec] = []

    train_id_lookup: dict[tuple[str, int, str], str] = {}

    for lang in cfg.data.languages:
        if lang not in LANGUAGE_METADATA:
            raise ValueError(f"Unsupported language code: {lang}")
        lang_name = LANGUAGE_METADATA[lang]["name"]

        for vocab_size in cfg.tokenizer.vocab_sizes:
            tok_dir = str(Path(cfg.tokenizer.output_dir) / cfg.name / lang / f"v{vocab_size}")
            data_dir = str(Path(cfg.data.processed_dir) / cfg.name / lang)

            for train_mode in ("canonical", "bpe_dropout"):
                run_id = f"{cfg.name}_{lang}_v{vocab_size}_{train_mode}_s{cfg.training.seed}"
                ckpt_dir = str(Path(cfg.training.checkpoint_dir) / run_id)
                dropout_p = cfg.tokenizer.dropout_p if train_mode == "bpe_dropout" else 0.0

                training_runs.append(
                    TrainingRunSpec(
                        run_id=run_id,
                        experiment_name=cfg.name,
                        language=lang,
                        language_name=lang_name,
                        vocab_size=vocab_size,
                        train_mode=train_mode,
                        dropout_p=dropout_p,
                        seed=cfg.training.seed,
                        tokenizer_dir=tok_dir,
                        checkpoint_dir=ckpt_dir,
                        data_dir=data_dir,
                    )
                )
                train_id_lookup[(lang, vocab_size, train_mode)] = run_id

            for cond, (train_mode, infer_mode) in CONDITION_MATRIX.items():
                train_run_id = train_id_lookup[(lang, vocab_size, train_mode)]
                eval_id = f"{cfg.name}_{lang}_v{vocab_size}_cond{cond}_s{cfg.training.seed}"
                ckpt_path = str(Path(cfg.training.checkpoint_dir) / train_run_id / "best.pt")
                pred_path = str(Path(cfg.evaluation.predictions_dir) / f"{eval_id}.jsonl")
                met_path = str(Path(cfg.evaluation.metrics_dir) / f"{eval_id}.json")

                evaluation_runs.append(
                    EvaluationRunSpec(
                        eval_id=eval_id,
                        experiment_name=cfg.name,
                        language=lang,
                        language_name=lang_name,
                        vocab_size=vocab_size,
                        condition=cond,
                        train_mode=train_mode,
                        infer_mode=infer_mode,
                        train_run_id=train_run_id,
                        dropout_p=cfg.tokenizer.dropout_p if infer_mode == "perturbed" else 0.0,
                        perturbation_seed=cfg.tokenizer.perturbation_seed,
                        tokenizer_dir=tok_dir,
                        checkpoint_path=ckpt_path,
                        prediction_path=pred_path,
                        metrics_path=met_path,
                    )
                )

    return {
        "experiment_name": cfg.name,
        "num_training_runs": len(training_runs),
        "num_evaluation_runs": len(evaluation_runs),
        "training_runs": [asdict(r) for r in training_runs],
        "evaluation_runs": [asdict(r) for r in evaluation_runs],
    }


def save_experiment_manifest(cfg: ExperimentConfig, output_path: str | Path | None = None) -> Path:
    """Write the generated experiment manifest JSON to disk."""
    manifest = generate_experiment_manifest(cfg)
    if output_path is None:
        output_path = Path(cfg.manifests_dir) / f"{cfg.name}_experiment_manifest.json"
    else:
        output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return output_path
