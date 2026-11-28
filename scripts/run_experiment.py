"""Run a single training or evaluation job from the experiment manifest."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import sys
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.data.dataset import ParallelTextDataset, load_flores_split
from src.evaluation.evaluate import evaluate_condition
from src.models.transformer import Seq2SeqTransformer
from src.tokenization.bpe_tokenizer import SubwordTokenizer
from src.training.trainer import Trainer
from src.utils.config import ExperimentConfig, load_config
from src.utils.manifest import generate_experiment_manifest
from src.utils.repro import set_seed


def _encode_pairs(
    raw_pairs: Sequence[tuple[str, str]],
    tok: SubwordTokenizer,
    dropout_p: float = 0.0,
    seed: int | None = None,
    max_seq_len: int = 128,
) -> list[tuple[list[int], list[int]]]:
    encoded: list[tuple[list[int], list[int]]] = []
    for idx, (src, tgt) in enumerate(raw_pairs):
        src_seed = None if seed is None else seed + 2 * idx
        tgt_seed = None if seed is None else seed + 2 * idx + 1
        src_ids = tok.encode(src, dropout_p=dropout_p, seed=src_seed)[: max_seq_len - 2]
        tgt_ids = tok.encode(tgt, dropout_p=dropout_p, seed=tgt_seed)[: max_seq_len - 2]
        encoded.append(([tok.bos_id, *src_ids, tok.eos_id], [tok.bos_id, *tgt_ids, tok.eos_id]))
    return encoded


def run_training(run_spec: dict, cfg: ExperimentConfig) -> dict:
    set_seed(run_spec["seed"])
    tok = SubwordTokenizer.from_dir(run_spec["tokenizer_dir"])
    train_ds = ParallelTextDataset(Path(run_spec["data_dir"]) / "train.jsonl")
    raw_train = list(train_ds)
    val_rows = load_flores_split(Path(cfg.data.raw_dir) / "flores200", "dev", run_spec["language"])
    raw_val = [(row["src"], row["tgt"]) for row in val_rows]

    dropout_p = float(run_spec["dropout_p"])
    max_len = cfg.model.max_seq_len
    train_encoded = (
        []
        if dropout_p > 0.0
        else _encode_pairs(raw_train, tok, dropout_p=0.0, max_seq_len=max_len)
    )
    val_encoded = _encode_pairs(raw_val, tok, dropout_p=0.0, max_seq_len=max_len)

    def _on_epoch_start(epoch: int) -> list[tuple[list[int], list[int]]]:
        if dropout_p <= 0.0:
            return train_encoded
        base = run_spec["seed"] + 10_000_000 + epoch * 1_000_003
        return _encode_pairs(
            raw_train,
            tok,
            dropout_p=dropout_p,
            seed=base,
            max_seq_len=max_len,
        )

    model = Seq2SeqTransformer(
        src_vocab_size=tok.vocab_size,
        tgt_vocab_size=tok.vocab_size,
        config=cfg.model,
    )
    trainer = Trainer(
        model=model,
        cfg=cfg,
        train_pairs=train_encoded,
        val_pairs=val_encoded,
        pad_id=tok.pad_id,
        checkpoint_dir=run_spec["checkpoint_dir"],
        run_metadata={"run_id": run_spec["run_id"], "dropout_p": dropout_p},
        on_epoch_start=_on_epoch_start,
        tokenizer_fingerprint=tok.fingerprint,
    )
    last_ckpt = Path(run_spec["checkpoint_dir"]) / "last.pt"
    resume_path = last_ckpt if last_ckpt.exists() else None
    return trainer.train(resume_path=resume_path)


def run_evaluation(eval_spec: dict, cfg: ExperimentConfig) -> tuple[dict, list[dict]]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = SubwordTokenizer.from_dir(eval_spec["tokenizer_dir"])
    model = Seq2SeqTransformer(
        src_vocab_size=tok.vocab_size,
        tgt_vocab_size=tok.vocab_size,
        config=cfg.model,
    )
    ckpt = torch.load(eval_spec["checkpoint_path"], map_location=device, weights_only=False)

    ckpt_fp = ckpt.get("tokenizer_fingerprint")
    if not ckpt_fp or ckpt_fp != tok.fingerprint:
        raise ValueError(
            f"Checkpoint tokenizer_fingerprint mismatch for '{eval_spec['checkpoint_path']}': "
            f"checkpoint={ckpt_fp!r}, tokenizer={tok.fingerprint!r}."
        )

    ckpt_model_cfg = ckpt.get("config", {}).get("model")
    expected_model_cfg = asdict(cfg.model)
    if ckpt_model_cfg != expected_model_cfg:
        raise ValueError(
            f"Checkpoint model config mismatch for '{eval_spec['checkpoint_path']}': "
            f"checkpoint={ckpt_model_cfg!r}, expected={expected_model_cfg!r}."
        )

    state_dict = ckpt["model"] if "model" in ckpt else ckpt["model_state_dict"]
    model.load_state_dict(state_dict)
    model.to(device)

    test_pairs = load_flores_split(
        Path(cfg.data.raw_dir) / "flores200", "devtest", eval_spec["language"]
    )
    return evaluate_condition(
        model=model,
        tokenizer=tok,
        test_pairs=test_pairs,
        infer_mode=eval_spec["infer_mode"],
        eval_cfg=cfg.evaluation,
        dropout_p=eval_spec["dropout_p"],
        perturbation_seed=eval_spec["perturbation_seed"],
        device=device,
        prediction_path=eval_spec["prediction_path"],
        metrics_path=eval_spec["metrics_path"],
        eval_id=eval_spec["eval_id"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single training or evaluation run.")
    parser.add_argument("--config", type=str, default="configs/pilot.yaml")
    parser.add_argument("--mode", choices=["train", "eval"], required=True)
    parser.add_argument("--id", type=str, required=True, help="run_id or eval_id from manifest.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    manifest = generate_experiment_manifest(cfg)

    if args.mode == "train":
        matches = [r for r in manifest["training_runs"] if r["run_id"] == args.id]
        if not matches:
            raise ValueError(f"Training run_id '{args.id}' not found in manifest.")
        run_training(matches[0], cfg)
    else:
        matches = [r for r in manifest["evaluation_runs"] if r["eval_id"] == args.id]
        if not matches:
            raise ValueError(f"Evaluation eval_id '{args.id}' not found in manifest.")
        run_evaluation(matches[0], cfg)


if __name__ == "__main__":
    main()
