"""Wave C GPU Qualification: Inference Equivalence (Agent 6) + Sustained Stability (Agent 7)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psutil
import torch

from src.data.dataset import ParallelTextDataset, load_flores_split
from src.evaluation.evaluate import evaluate_condition
from src.models.transformer import Seq2SeqTransformer
from src.tokenization.bpe_tokenizer import SubwordTokenizer
from src.training.trainer import Trainer
from src.utils.config import load_config
from src.utils.hardware import estimate_experiment_hours
from src.utils.repro import set_seed


def _encode(pairs, tok: SubwordTokenizer, dropout_p: float = 0.0, seed: int | None = None, max_seq_len: int = 128):
    out = []
    for idx, (src, tgt) in enumerate(pairs):
        s_seed = None if seed is None else seed + 2 * idx
        t_seed = None if seed is None else seed + 2 * idx + 1
        s = tok.encode(src, dropout_p=dropout_p, seed=s_seed)[: max_seq_len - 2]
        t = tok.encode(tgt, dropout_p=dropout_p, seed=t_seed)[: max_seq_len - 2]
        out.append(([tok.bos_id, *s, tok.eos_id], [tok.bos_id, *t, tok.eos_id]))
    return out


def _query_gpu_telemetry() -> dict:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.sm,memory.used,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        parts = [p.strip() for p in res.stdout.strip().split(",")]
        return {
            "temp_c": float(parts[0]),
            "power_w": float(parts[1]),
            "sm_clock_mhz": float(parts[2]),
            "vram_used_mb": float(parts[3]),
            "vram_free_mb": float(parts[4]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def run_agent6_inference_qualification() -> dict:
    print("=== Wave C Phase 1 (Agent 6): Compatible Inference Equivalence ===")
    cfg = load_config("configs/pilot.yaml")
    set_seed(42)
    tok = SubwordTokenizer.from_dir("artifacts/tokenizers/pilot/hi/v8000")
    train_raw = list(ParallelTextDataset("data/processed/pilot/hi/train.jsonl"))
    val_rows = load_flores_split("data/raw/flores200", "dev", "hi")
    val_raw = [(r["src"], r["tgt"]) for r in val_rows]

    train_enc = _encode(train_raw, tok, max_seq_len=cfg.model.max_seq_len)
    val_enc = _encode(val_raw, tok, max_seq_len=cfg.model.max_seq_len)

    qual_dir = Path("artifacts/checkpoints/pilot_qual_m13_hi_v8000")
    if qual_dir.exists():
        shutil.rmtree(qual_dir)
    qual_dir.mkdir(parents=True, exist_ok=True)

    cfg.training.max_steps = 200
    cfg.training.batch_tokens = 4096
    cfg.training.grad_accum_steps = 1
    cfg.training.max_batch_sentences = 64
    cfg.training.mixed_precision = "bf16"
    cfg.training.eval_every_steps = 100
    cfg.training.save_every_steps = 200
    cfg.training.log_every_steps = 50

    model = Seq2SeqTransformer(tok.vocab_size, tok.vocab_size, config=cfg.model)
    trainer = Trainer(
        model=model,
        cfg=cfg,
        train_pairs=train_enc,
        val_pairs=val_enc,
        pad_id=tok.pad_id,
        checkpoint_dir=qual_dir,
        tokenizer_fingerprint=tok.fingerprint,
        run_metadata={"m13_qualification": True, "lang": "hi", "vocab": 8000},
    )
    train_summary = trainer.train()

    # Load back with fingerprint verification
    ckpt = torch.load(qual_dir / "last.pt", map_location="cuda", weights_only=False)
    assert ckpt.get("tokenizer_fingerprint") == tok.fingerprint
    model_eval = Seq2SeqTransformer(tok.vocab_size, tok.vocab_size, config=cfg.model)
    model_eval.load_state_dict(ckpt["model"])
    model_eval.to("cuda")

    # Batch-size equivalence sweep on 64 dev sentences
    batch_results = {}
    for bs in (1, 8, 16, 32):
        cfg.evaluation.batch_size = bs
        t0 = time.perf_counter()
        summary, recs = evaluate_condition(
            model=model_eval, tokenizer=tok, test_pairs=val_rows[:64],
            infer_mode="canonical", eval_cfg=cfg.evaluation, device="cuda", strict_nfc_roundtrip=True,
        )
        elapsed = time.perf_counter() - t0
        batch_results[str(bs)] = {
            "elapsed_sec": round(elapsed, 4),
            "sent_per_sec": round(64 / elapsed, 4),
            "bleu": summary["bleu"]["score"],
            "chrfpp": summary["chrfpp"]["score"],
            "hyps": [r["hyp"] for r in recs],
        }

    base_hyps = batch_results["1"]["hyps"]
    exact_matches = {bs: (res["hyps"] == base_hyps) for bs, res in batch_results.items()}
    for res in batch_results.values():
        res.pop("hyps")

    # Full 100 and 997 dev_hi benchmarks at batch_size=32
    cfg.evaluation.batch_size = 32
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    sum_100, _ = evaluate_condition(
        model=model_eval, tokenizer=tok, test_pairs=val_rows[:100],
        infer_mode="canonical", eval_cfg=cfg.evaluation, device="cuda", strict_nfc_roundtrip=True,
    )
    el_100 = time.perf_counter() - t0

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    sum_997, _ = evaluate_condition(
        model=model_eval, tokenizer=tok, test_pairs=val_rows,
        infer_mode="canonical", eval_cfg=cfg.evaluation, device="cuda", strict_nfc_roundtrip=True,
    )
    el_997 = time.perf_counter() - t0

    m11_baseline = 0.1938
    report = {
        "checkpoint": str(qual_dir / "last.pt"),
        "tokenizer_fingerprint": tok.fingerprint,
        "train_val_loss": train_summary["last_val_loss"],
        "batch_size_sweep_64": batch_results,
        "batch_size_exact_hyp_match_vs_bs1": exact_matches,
        "dev_100": {
            "elapsed_sec": round(el_100, 4),
            "sent_per_sec": round(100 / el_100, 4),
            "speedup_vs_m11": round((100 / el_100) / m11_baseline, 2),
            "bleu": sum_100["bleu"]["score"],
            "chrfpp": sum_100["chrfpp"]["score"],
            "nfc_roundtrip_verified": True,
        },
        "dev_997": {
            "elapsed_sec": round(el_997, 4),
            "sent_per_sec": round(997 / el_997, 4),
            "speedup_vs_m11": round((997 / el_997) / m11_baseline, 2),
            "bleu": sum_997["bleu"]["score"],
            "chrfpp": sum_997["chrfpp"]["score"],
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024**2), 2),
            "nfc_roundtrip_verified": True,
        },
    }
    return report


def run_agent7_gpu_stability() -> dict:
    print("=== Wave C Phase 2 (Agent 7): Sustained GPU Stability Qualification ===")
    workloads = [
        {"name": "hi_v16000_canonical_fp16", "lang": "hi", "vocab": 16000, "dropout_p": 0.0, "mp": "fp16", "bt": 4096, "ga": 2, "max_sent": 64, "steps": 300, "resume_at": None},
        {"name": "ta_v16000_canonical_bf16", "lang": "ta", "vocab": 16000, "dropout_p": 0.0, "mp": "bf16", "bt": 8192, "ga": 1, "max_sent": 128, "steps": 300, "resume_at": None},
        {"name": "bn_v16000_bpedrop_fp16_resume", "lang": "bn", "vocab": 16000, "dropout_p": 0.1, "mp": "fp16", "bt": 4096, "ga": 2, "max_sent": 64, "steps": 300, "resume_at": 150},
    ]

    results = []
    temp_root = Path("artifacts/checkpoints/_m13_stress_tmp")
    if temp_root.exists():
        shutil.rmtree(temp_root)
    temp_root.mkdir(parents=True, exist_ok=True)

    for w in workloads:
        cfg = load_config("configs/full.yaml")
        set_seed(42)
        tok = SubwordTokenizer.from_dir(f"artifacts/tokenizers/full/{w['lang']}/v{w['vocab']}")
        train_raw = list(ParallelTextDataset(f"data/processed/full/{w['lang']}/train.jsonl"))
        val_rows = load_flores_split("data/raw/flores200", "dev", w["lang"])
        val_raw = [(r["src"], r["tgt"]) for r in val_rows]

        train_enc = _encode(train_raw, tok, dropout_p=w["dropout_p"], seed=42 + 10_000_000, max_seq_len=cfg.model.max_seq_len)
        val_enc = _encode(val_raw, tok, dropout_p=0.0, max_seq_len=cfg.model.max_seq_len)

        w_dir = temp_root / w["name"]
        w_dir.mkdir(parents=True, exist_ok=True)
        cfg.training.mixed_precision = w["mp"]
        cfg.training.batch_tokens = w["bt"]
        cfg.training.grad_accum_steps = w["ga"]
        cfg.training.max_batch_sentences = w["max_sent"]
        cfg.training.eval_every_steps = 150
        cfg.training.save_every_steps = 150
        cfg.training.log_every_steps = 50

        tel_before = _query_gpu_telemetry()
        torch.cuda.reset_peak_memory_stats()

        if w["resume_at"]:
            cfg.training.max_steps = w["resume_at"]
            m1 = Seq2SeqTransformer(tok.vocab_size, tok.vocab_size, config=cfg.model)
            t1 = Trainer(m1, cfg, train_pairs=train_enc, val_pairs=val_enc, pad_id=tok.pad_id, checkpoint_dir=w_dir, tokenizer_fingerprint=tok.fingerprint)
            t1.train()

            cfg.training.max_steps = w["steps"]
            m2 = Seq2SeqTransformer(tok.vocab_size, tok.vocab_size, config=cfg.model)
            t2 = Trainer(m2, cfg, train_pairs=train_enc, val_pairs=val_enc, pad_id=tok.pad_id, checkpoint_dir=w_dir, tokenizer_fingerprint=tok.fingerprint)
            summary = t2.train(resume_from_checkpoint_path := (w_dir / "last.pt")) if False else t2.train(resume_path=w_dir / "last.pt")
        else:
            cfg.training.max_steps = w["steps"]
            m = Seq2SeqTransformer(tok.vocab_size, tok.vocab_size, config=cfg.model)
            t = Trainer(m, cfg, train_pairs=train_enc, val_pairs=val_enc, pad_id=tok.pad_id, checkpoint_dir=w_dir, tokenizer_fingerprint=tok.fingerprint)
            summary = t.train()

        tel_after = _query_gpu_telemetry()
        logs = [json.loads(l) for l in (w_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        tr_logs = [r for r in logs if r.get("event") == "train"]
        val_logs = [r for r in logs if r.get("event") == "val"]
        tok_s_vals = [r["tokens_per_sec"] for r in tr_logs]

        results.append({
            "workload": w["name"],
            "steps": summary["final_step"],
            "resumed_at": w["resume_at"],
            "total_train_wall_sec": round(summary["total_train_wall_sec"], 2),
            "sustained_steps_per_sec": round(summary["final_step"] / summary["total_train_wall_sec"], 3),
            "sustained_non_pad_tgt_tok_per_sec": round(summary["total_non_pad_tgt_tokens"] / summary["total_train_wall_sec"], 2),
            "window_tok_s_min": min(tok_s_vals),
            "window_tok_s_max": max(tok_s_vals),
            "total_non_pad_tgt_tokens": summary["total_non_pad_tgt_tokens"],
            "total_non_pad_src_tokens": summary["total_non_pad_src_tokens"],
            "total_padded_tokens": summary["total_padded_tokens"],
            "total_samples_processed": summary["total_samples_processed"],
            "total_oom_recoveries": summary["total_oom_recoveries"],
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024**2), 2),
            "val_losses": [round(r["val_loss"], 4) for r in val_logs],
            "all_losses_finite": all(torch.isfinite(torch.tensor(r["loss"])) for r in tr_logs),
            "gpu_telemetry_before": tel_before,
            "gpu_telemetry_after": tel_after,
            "ram_rss_mb": round(psutil.Process().memory_info().rss / (1024**2), 1),
        })
        shutil.rmtree(w_dir)

    shutil.rmtree(temp_root, ignore_errors=True)
    return {"workloads": results}


def main() -> None:
    inf_report = run_agent6_inference_qualification()
    stab_report = run_agent7_gpu_stability()

    out = {"inference_qualification": inf_report, "gpu_stability": stab_report}
    Path("reports/m13_release_freeze/wave_c_gpu_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== WAVE C COMPLETE ===")


if __name__ == "__main__":
    main()
