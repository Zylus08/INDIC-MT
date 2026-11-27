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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config
from src.utils.manifest import generate_experiment_manifest


def is_training_complete(run_spec: dict, max_steps: int) -> bool:
    ckpt = Path(run_spec["checkpoint_dir"]) / "last.pt"
    log_path = Path(run_spec["checkpoint_dir"]) / "train_log.jsonl"
    if not ckpt.exists() or not log_path.exists():
        return False
    last_step = 0
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                last_step = max(last_step, int(rec.get("step", 0)))
    return last_step >= max_steps


def is_eval_complete(eval_spec: dict) -> bool:
    return Path(eval_spec["metrics_path"]).exists() and Path(eval_spec["prediction_path"]).exists()


def main() -> None:
    parser = argparse.ArgumentParser(description="Resource-aware INDIC-MT experiment scheduler.")
    parser.add_argument("--config", type=str, default="configs/pilot.yaml")
    parser.add_argument("--execute", action="store_true", help="Actually execute pending runs.")
    parser.add_argument("--eval-only", action="store_true", help="Only run evaluations for completed checkpoints.")
    parser.add_argument("--languages", nargs="*", default=None, help="Optional language filter.")
    args = parser.parse_args()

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
