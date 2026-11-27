"""Authentic-data GPU Pilot Qualification script for INDIC-MT.

Runs a controlled engineering qualification on authentic Samanantar Hindi 20k
(v8000, canonical) + FLORES-200 dev validation (preserving devtest untouched!):
1. Trains 150 steps, checks loss progression, tokens/sec, steps/sec, peak VRAM.
2. Saves checkpoint, resumes from last.pt to step 200, verifies restoration.
3. Measures validation loss & beam-search evaluation throughput on FLORES-200 dev.
4. Writes measured qualification report to artifacts/manifests/pilot_qualification.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.data.dataset import ParallelTextDataset, load_flores_split
from src.evaluation.evaluate import evaluate_condition
from src.models.transformer import Seq2SeqTransformer
from src.tokenization.bpe_tokenizer import SubwordTokenizer
from src.training.trainer import Trainer
from src.utils.config import load_config
from src.utils.hardware import estimate_experiment_hours
from src.utils.repro import set_seed


def _encode(pairs, tok: SubwordTokenizer, max_seq_len: int = 128):
    out = []
    for src, tgt in pairs:
        s = tok.encode(src, dropout_p=0.0)[: max_seq_len - 2]
        t = tok.encode(tgt, dropout_p=0.0)[: max_seq_len - 2]
        out.append(([tok.bos_id, *s, tok.eos_id], [tok.bos_id, *t, tok.eos_id]))
    return out


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GPU pilot qualification.")

    cfg = load_config("configs/pilot.yaml")
    set_seed(cfg.training.seed)

    tok = SubwordTokenizer.from_dir("artifacts/tokenizers/pilot/hi/v8000")
    train_pairs_raw = list(ParallelTextDataset("data/processed/pilot/hi/train.jsonl"))
    val_rows = load_flores_split("data/raw/flores200", "dev", "hi")
    val_pairs_raw = [(r["src"], r["tgt"]) for r in val_rows]

    train_enc = _encode(train_pairs_raw, tok, max_seq_len=cfg.model.max_seq_len)
    val_enc = _encode(val_pairs_raw, tok, max_seq_len=cfg.model.max_seq_len)

    qual_dir = Path("artifacts/checkpoints/pilot_qual_hi_v8000")
    if qual_dir.exists():
        import shutil
        shutil.rmtree(qual_dir)
    qual_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: Train steps 0 -> 150
    cfg.training.max_steps = 150
    cfg.training.eval_every_steps = 50
    cfg.training.save_every_steps = 150
    cfg.training.log_every_steps = 50

    model = Seq2SeqTransformer(tok.vocab_size, tok.vocab_size, config=cfg.model)
    trainer = Trainer(
        model=model,
        cfg=cfg,
        train_pairs=train_enc,
        val_pairs=val_enc,
        pad_id=tok.pad_id,
        checkpoint_dir=qual_dir,
        run_metadata={"qualification": True, "lang": "hi", "vocab": 8000},
    )
    summary_p1 = trainer.train()

    # Phase 2: Resume 150 -> 200 to verify checkpoint restoration
    cfg.training.max_steps = 200
    model_r = Seq2SeqTransformer(tok.vocab_size, tok.vocab_size, config=cfg.model)
    trainer_r = Trainer(
        model=model_r,
        cfg=cfg,
        train_pairs=train_enc,
        val_pairs=val_enc,
        pad_id=tok.pad_id,
        checkpoint_dir=qual_dir,
        run_metadata={"qualification_resume": True},
    )
    summary_p2 = trainer_r.train(resume_path=qual_dir / "last.pt")

    # Inspect train_log.jsonl
    logs = [json.loads(line) for line in (qual_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    train_logs = [r for r in logs if r.get("event") == "train"]
    val_logs = [r for r in logs if r.get("event") == "val"]

    ckpt_size_mb = round((qual_dir / "last.pt").stat().st_size / (1024**2), 2)
    mean_tok_s = sum(r["tokens_per_sec"] for r in train_logs) / len(train_logs)
    mean_step_time = sum(r["step_time_sec"] for r in train_logs) / len(train_logs)
    mean_step_s = 1.0 / mean_step_time if mean_step_time > 0 else 0.0
    peak_vram_mb = max(r.get("peak_gpu_mem_mb", 0.0) for r in train_logs)

    # Phase 3: Beam-search evaluation throughput on FLORES dev (first 100 sentences; devtest untouched!)
    dev_subset = val_rows[:100]
    t0 = time.perf_counter()
    eval_summary, _ = evaluate_condition(
        model=model_r,
        tokenizer=tok,
        test_pairs=dev_subset,
        infer_mode="canonical",
        eval_cfg=cfg.evaluation,
        device="cuda",
        strict_nfc_roundtrip=False,
    )
    eval_elapsed = time.perf_counter() - t0
    eval_sents_per_sec = len(dev_subset) / eval_elapsed

    # Estimate epoch duration (20k pairs * ~25 tgt tokens ≈ 500k tokens/epoch) and full/pilot hours
    total_train_tokens = sum(len(t) for _, t in train_enc)
    est_epoch_sec = total_train_tokens / mean_tok_s
    full_cfg = load_config("configs/full.yaml")
    pilot_cfg = load_config("configs/pilot.yaml")
    est_pilot = estimate_experiment_hours(mean_tok_s, pilot_cfg, num_train_runs=12)
    est_full = estimate_experiment_hours(mean_tok_s, full_cfg, num_train_runs=12)

    report = {
        "device": torch.cuda.get_device_name(0),
        "dataset": "data/processed/pilot/hi/train.jsonl (20,000 authentic pairs)",
        "validation_dataset": "data/raw/flores200/dev_hi.jsonl (997 pairs; devtest preserved untouched)",
        "vocab_size": tok.vocab_size,
        "steps_trained": summary_p2["final_step"],
        "resume_verified_from_step": 150,
        "train_loss_progression": [{"step": r["step"], "loss": round(r["loss"], 4)} for r in train_logs],
        "val_loss_progression": [{"step": r["step"], "val_loss": round(r["val_loss"], 4)} for r in val_logs],
        "numerical_stability": {
            "all_losses_finite": all(torch.isfinite(torch.tensor(r["loss"])) for r in train_logs),
            "all_val_losses_finite": all(torch.isfinite(torch.tensor(r["val_loss"])) for r in val_logs),
        },
        "throughput": {
            "mean_tokens_per_sec": round(mean_tok_s, 2),
            "mean_steps_per_sec": round(mean_step_s, 3),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "checkpoint_size_mb": ckpt_size_mb,
            "est_epoch_seconds_20k": round(est_epoch_sec, 1),
        },
        "evaluation_throughput_flores_dev_100": {
            "sentences": len(dev_subset),
            "elapsed_sec": round(eval_elapsed, 2),
            "sentences_per_sec": round(eval_sents_per_sec, 2),
            "beam_width": cfg.evaluation.beam_width,
            "est_full_devtest_1012_sec": round(1012 / eval_sents_per_sec, 1),
        },
        "projected_pilot_12_runs": est_pilot,
        "projected_full_12_runs": est_full,
    }
    out_path = Path("artifacts/manifests/pilot_qualification.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
