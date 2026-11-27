"""Resource-aware experiment scheduler for INDIC-MT.

Enumerates all 12 training runs and 24 evaluation runs from the manifest,
supports checkpoint resumption, failed-run recovery, independent evaluation
of completed checkpoints, and accurate completion accounting.
Requires explicit --execute flag (or --dry-run by default) so students
consciously authorize compute runs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config
from src.utils.manifest import generate_experiment_manifest


def is_training_complete(
    run_spec: dict,
    max_steps: int,
    require_best: bool = True,
) -> bool:
    """Return True only if training reached max_steps with valid checkpoints and log."""
    ckpt_dir = Path(run_spec["checkpoint_dir"])
    ckpt = ckpt_dir / "last.pt"
    best_ckpt = ckpt_dir / "best.pt"
    log_path = ckpt_dir / "train_log.jsonl"
    if not ckpt.exists() or ckpt.stat().st_size == 0:
        return False
    if not log_path.exists() or log_path.stat().st_size == 0:
        return False

    last_step = 0
    has_val_event = False
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not isinstance(rec, dict):
                    return False
                last_step = max(last_step, int(rec.get("step", 0)))
                if rec.get("event") == "val":
                    has_val_event = True
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return False

    if (require_best or has_val_event) and (
        not best_ckpt.exists() or best_ckpt.stat().st_size == 0
    ):
        return False

    return last_step >= max_steps


def is_eval_complete(eval_spec: dict) -> bool:
    """Return True only if prediction file exists and metrics JSON has bleu & chrfpp."""
    metrics_path = Path(eval_spec["metrics_path"])
    prediction_path = Path(eval_spec["prediction_path"])
    if not metrics_path.exists() or metrics_path.stat().st_size == 0:
        return False
    if not prediction_path.exists() or prediction_path.stat().st_size == 0:
        return False

    try:
        with open(metrics_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return False

    if not isinstance(data, dict):
        return False
    if data.get("bleu") is None or data.get("chrfpp") is None:
        return False
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Resource-aware INDIC-MT experiment scheduler.")
    parser.add_argument("--config", type=str, default="configs/pilot.yaml")
    parser.add_argument("--execute", action="store_true", help="Actually execute pending runs.")
    parser.add_argument("--eval-only", action="store_true", help="Only run evaluations for completed checkpoints.")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow CPU training execution when CUDA is unavailable (only for tiny smoke runs).",
    )
    parser.add_argument("--languages", nargs="*", default=None, help="Optional language filter.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    manifest = generate_experiment_manifest(cfg)

    train_runs = manifest["training_runs"]
    eval_runs = manifest["evaluation_runs"]
    if args.languages:
        train_runs = [r for r in train_runs if r["language"] in args.languages]
        eval_runs = [r for r in eval_runs if r["language"] in args.languages]

    completed_train = sum(is_training_complete(r, cfg.training.max_steps) for r in train_runs)
    completed_eval = sum(is_eval_complete(r) for r in eval_runs)
    print(
        f"Scheduler status ({cfg.name}): "
        f"Training {completed_train}/{len(train_runs)} complete | "
        f"Evaluation {completed_eval}/{len(eval_runs)} complete"
    )

    if not args.execute:
        print("Dry-run mode (pass --execute to launch pending runs).")
        return

    if not args.eval_only and not torch.cuda.is_available() and not args.allow_cpu:
        print(
            "Error: CUDA is unavailable (torch.cuda.is_available() is False). "
            "Refusing to launch training on CPU to prevent prohibitively expensive runs. "
            "Use `.venv-cuda\\Scripts\\python.exe` for GPU training, or pass `--allow-cpu` "
            "explicitly for tiny smoke runs.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if not args.eval_only:
        for r in train_runs:
            if is_training_complete(r, cfg.training.max_steps):
                print(f"[SKIP] Train {r['run_id']} already complete.")
                continue
            print(f"[RUN] Train {r['run_id']}...")
            subprocess.run(
                [sys.executable, "scripts/run_experiment.py", "--config", args.config, "--mode", "train", "--id", r["run_id"]],
                check=True,
            )

    for e in eval_runs:
        if is_eval_complete(e):
            print(f"[SKIP] Eval {e['eval_id']} already complete.")
            continue
        if not Path(e["checkpoint_path"]).exists():
            print(f"[WAIT] Eval {e['eval_id']} missing checkpoint {e['checkpoint_path']}.")
            continue
        print(f"[RUN] Eval {e['eval_id']}...")
        subprocess.run(
            [sys.executable, "scripts/run_experiment.py", "--config", args.config, "--mode", "eval", "--id", e["eval_id"]],
            check=True,
        )


if __name__ == "__main__":
    main()
