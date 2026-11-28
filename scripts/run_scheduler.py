"""Resource-aware experiment scheduler for INDIC-MT.

Enumerates all 12 training runs and 24 evaluation runs from the manifest,
supports checkpoint resumption, failed-run recovery, independent evaluation
of completed checkpoints, accurate completion/token accounting, throughput-based
ETA estimation, and strict pilot-vs-full artifact isolation.
Requires explicit --execute flag (or --dry-run by default) so students
consciously authorize compute runs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import ExperimentConfig, load_config
from src.utils.hardware import estimate_experiment_hours
from src.utils.manifest import generate_experiment_manifest

DEFAULT_FALLBACK_TOKENS_PER_SEC = 4000.0


def _read_train_log_stats(log_path: Path) -> tuple[int, bool, int | None, bool]:
    """Parse train_log.jsonl and return (max_step, has_val_event, explicit_tokens, is_valid)."""
    if not log_path.exists() or log_path.stat().st_size == 0:
        return 0, False, None, False

    last_step = 0
    has_val_event = False
    cumulative_tokens: int | None = None
    summed_window_tokens = 0
    has_window_tokens = False

    try:
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not isinstance(rec, dict):
                    return 0, False, None, False
                last_step = max(last_step, int(rec.get("step", 0)))
                if rec.get("event") == "val":
                    has_val_event = True
                for key in ("actual_tokens", "total_tokens"):
                    if rec.get(key) is not None:
                        val = int(rec[key])
                        cumulative_tokens = val if cumulative_tokens is None else max(cumulative_tokens, val)
                if rec.get("tokens") is not None:
                    summed_window_tokens += int(rec["tokens"])
                    has_window_tokens = True
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return 0, False, None, False

    explicit_tokens = cumulative_tokens if cumulative_tokens is not None else (
        summed_window_tokens if has_window_tokens else None
    )
    return last_step, has_val_event, explicit_tokens, True


def _read_checkpoint_progress(ckpt_path: Path) -> tuple[int, int | None]:
    """Safely inspect last.pt for step and optional token counters."""
    if not ckpt_path.exists() or ckpt_path.stat().st_size == 0:
        return 0, None
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception:
        return 0, None
    if not isinstance(payload, dict):
        return 0, None

    step = int(payload.get("step", 0) or 0)
    tokens: int | None = None
    for key in ("actual_tokens", "total_tokens"):
        if payload.get(key) is not None:
            tokens = int(payload[key])
            break
    return step, tokens


def get_run_progress(run_spec: dict[str, Any], cfg: ExperimentConfig) -> dict[str, int]:
    """Return actual optimizer steps and processed tokens from train_log.jsonl / last.pt."""
    ckpt_dir = Path(run_spec["checkpoint_dir"])
    log_step, _, log_tokens, log_valid = _read_train_log_stats(ckpt_dir / "train_log.jsonl")
    ckpt_step, ckpt_tokens = _read_checkpoint_progress(ckpt_dir / "last.pt")

    actual_steps = max(log_step if log_valid else 0, ckpt_step)
    tokens_per_step = int(cfg.training.batch_tokens) * int(cfg.training.grad_accum_steps)

    if log_tokens is not None and ckpt_tokens is not None:
        actual_tokens = max(log_tokens, ckpt_tokens)
    elif log_tokens is not None:
        actual_tokens = log_tokens
    elif ckpt_tokens is not None:
        actual_tokens = ckpt_tokens
    else:
        actual_tokens = actual_steps * tokens_per_step

    return {
        "actual_steps": actual_steps,
        "actual_tokens": actual_tokens,
    }


def _is_valid_checkpoint(ckpt_path: Path) -> bool:
    """Return True if ``ckpt_path`` exists, is non-empty, and loads cleanly as a dict."""
    if not ckpt_path.exists() or ckpt_path.stat().st_size == 0:
        return False
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    return isinstance(payload, dict)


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
    if not _is_valid_checkpoint(ckpt):
        return False

    last_step, has_val_event, _, is_valid = _read_train_log_stats(log_path)
    if not is_valid:
        return False

    if (require_best or has_val_event) and not _is_valid_checkpoint(best_ckpt):
        return False

    return last_step >= max_steps


def is_eval_complete(eval_spec: dict) -> bool:
    """Return True only if prediction JSONL has >=1 valid record and metrics JSON has bleu & chrfpp."""
    metrics_path = Path(eval_spec["metrics_path"])
    prediction_path = Path(eval_spec["prediction_path"])
    if not metrics_path.exists() or metrics_path.stat().st_size == 0:
        return False
    if not prediction_path.exists() or prediction_path.stat().st_size == 0:
        return False

    has_valid_prediction = False
    try:
        with open(prediction_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if isinstance(rec, dict) and all(k in rec for k in ("src", "ref", "hyp")):
                    has_valid_prediction = True
                    break
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return False

    if not has_valid_prediction:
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


def _assert_relative_prefix(
    path_str: str,
    base_dir: str,
    expected_prefix: str,
    forbidden_name: str | None,
    field_label: str,
) -> None:
    """Ensure an artifact path resides under base_dir and starts with expected_prefix."""
    try:
        rel = Path(path_str).relative_to(Path(base_dir))
    except ValueError as exc:
        raise ValueError(
            f"Isolation violation for {field_label}: '{path_str}' is outside '{base_dir}'."
        ) from exc

    parts = rel.parts
    if not parts or not parts[0].startswith(expected_prefix):
        raise ValueError(
            f"Isolation violation for {field_label}: '{path_str}' does not start with '{expected_prefix}'."
        )
    if forbidden_name is not None:
        for part in parts:
            if part == forbidden_name or part.startswith(f"{forbidden_name}_"):
                raise ValueError(
                    f"Isolation violation for {field_label}: '{path_str}' references '{forbidden_name}'."
                )


def validate_experiment_isolation(
    cfg: ExperimentConfig,
    train_runs: list[dict[str, Any]],
    eval_runs: list[dict[str, Any]],
) -> None:
    """Verify that pilot and full artifacts cannot contaminate each other."""
    exp_name = cfg.name
    forbidden_name = "pilot" if exp_name == "full" else ("full" if exp_name == "pilot" else None)

    for r in train_runs:
        if r.get("experiment_name") != exp_name:
            raise ValueError(
                f"Isolation violation: training run '{r.get('run_id')}' has experiment_name="
                f"'{r.get('experiment_name')}', expected '{exp_name}'."
            )
        run_id = str(r["run_id"])
        if not run_id.startswith(f"{exp_name}_"):
            raise ValueError(
                f"Isolation violation: run_id '{run_id}' must start with '{exp_name}_'."
            )
        if forbidden_name and run_id.startswith(f"{forbidden_name}_"):
            raise ValueError(
                f"Isolation violation: run_id '{run_id}' references '{forbidden_name}'."
            )
        _assert_relative_prefix(
            r["checkpoint_dir"], cfg.training.checkpoint_dir, f"{exp_name}_", forbidden_name, "checkpoint_dir"
        )
        _assert_relative_prefix(
            r["tokenizer_dir"], cfg.tokenizer.output_dir, exp_name, forbidden_name, "tokenizer_dir"
        )
        _assert_relative_prefix(
            r["data_dir"], cfg.data.processed_dir, exp_name, forbidden_name, "data_dir"
        )

    for e in eval_runs:
        if e.get("experiment_name") != exp_name:
            raise ValueError(
                f"Isolation violation: eval run '{e.get('eval_id')}' has experiment_name="
                f"'{e.get('experiment_name')}', expected '{exp_name}'."
            )
        eval_id = str(e["eval_id"])
        train_run_id = str(e["train_run_id"])
        if not eval_id.startswith(f"{exp_name}_"):
            raise ValueError(
                f"Isolation violation: eval_id '{eval_id}' must start with '{exp_name}_'."
            )
        if not train_run_id.startswith(f"{exp_name}_"):
            raise ValueError(
                f"Isolation violation: train_run_id '{train_run_id}' must start with '{exp_name}_'."
            )
        _assert_relative_prefix(
            e["checkpoint_path"], cfg.training.checkpoint_dir, f"{exp_name}_", forbidden_name, "checkpoint_path"
        )
        _assert_relative_prefix(
            e["tokenizer_dir"], cfg.tokenizer.output_dir, exp_name, forbidden_name, "tokenizer_dir"
        )
        _assert_relative_prefix(
            e["prediction_path"], cfg.evaluation.predictions_dir, f"{exp_name}_", forbidden_name, "prediction_path"
        )
        _assert_relative_prefix(
            e["metrics_path"], cfg.evaluation.metrics_dir, f"{exp_name}_", forbidden_name, "metrics_path"
        )


def _load_from_pilot_qualification(path: Path) -> tuple[float, float | None, float | None, str] | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    throughput = data.get("throughput", {})
    tok_s = throughput.get("mean_tokens_per_sec")
    steps_s = throughput.get("mean_steps_per_sec")
    steps_s_val = float(steps_s) if isinstance(steps_s, (int, float)) and steps_s > 0 else None
    if isinstance(tok_s, (int, float)) and tok_s > 0:
        eval_sec = data.get("evaluation_throughput_flores_dev_100", {}).get(
            "est_full_devtest_1012_sec"
        )
        eval_sec_val = float(eval_sec) if isinstance(eval_sec, (int, float)) and eval_sec > 0 else None
        return float(tok_s), steps_s_val, eval_sec_val, str(path.name)
    return None


def _load_from_gpu_benchmark(path: Path, cfg: ExperimentConfig) -> tuple[float, float | None, float | None, str] | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    results = data.get("throughput_results", [])
    if not isinstance(results, list):
        return None
    ok_rows = [
        r for r in results
        if isinstance(r, dict)
        and r.get("status") == "ok"
        and isinstance(r.get("tokens_per_sec"), (int, float))
        and r["tokens_per_sec"] > 0
    ]
    if not ok_rows:
        return None
    target_prec = "fp32" if cfg.training.mixed_precision == "no" else cfg.training.mixed_precision
    target_budget = int(cfg.training.batch_tokens)
    exact = [
        r for r in ok_rows
        if r.get("precision") == target_prec and int(r.get("token_budget", 0)) == target_budget
    ]
    prec_only = [r for r in ok_rows if r.get("precision") == target_prec]
    chosen = exact[0] if exact else (prec_only[-1] if prec_only else ok_rows[-1])
    step_ms = chosen.get("mean_step_time_ms")
    grad_accum = max(1, int(cfg.training.grad_accum_steps))
    steps_s_val = (
        1000.0 / (float(step_ms) * grad_accum)
        if isinstance(step_ms, (int, float)) and step_ms > 0
        else None
    )
    return float(chosen["tokens_per_sec"]), steps_s_val, None, str(path.name)


def load_measured_throughput_details(cfg: ExperimentConfig) -> tuple[float, float | None, float | None, str]:
    """Load measured tokens/sec, optional steps/sec, optional eval sec/run, and source name."""
    manifest_dirs = [Path(cfg.manifests_dir)]
    default_dir = Path("artifacts/manifests")
    if manifest_dirs[0].resolve() != default_dir.resolve():
        manifest_dirs.append(default_dir)

    for mdir in manifest_dirs:
        qual = _load_from_pilot_qualification(mdir / "pilot_qualification.json")
        if qual is not None:
            return qual
        bench = _load_from_gpu_benchmark(mdir / "gpu_benchmark.json", cfg)
        if bench is not None:
            return bench

    return DEFAULT_FALLBACK_TOKENS_PER_SEC, None, None, "fallback_default"


def load_measured_throughput(cfg: ExperimentConfig) -> tuple[float, float | None, str]:
    """Load measured tokens/sec (and optional eval sec/run) from qualification or benchmark manifests."""
    tok_s, _, eval_sec, source = load_measured_throughput_details(cfg)
    return tok_s, eval_sec, source


def compute_scheduler_eta(
    cfg: ExperimentConfig,
    train_runs: list[dict[str, Any]],
    eval_runs: list[dict[str, Any]],
    *,
    eval_only: bool = False,
) -> dict[str, Any]:
    """Estimate remaining training and evaluation hours using consistent step/non-pad-token units."""
    tokens_per_sec, steps_per_sec, eval_sec_per_run, source = load_measured_throughput_details(cfg)
    full_run_est = estimate_experiment_hours(
        tokens_per_sec,
        cfg,
        num_train_runs=1,
        measured_steps_per_sec=steps_per_sec,
    )
    per_run_hours = float(full_run_est["per_run_hours"])

    max_steps = max(1, int(cfg.training.max_steps))
    train_hours = 0.0
    if not eval_only:
        for r in train_runs:
            if is_training_complete(r, cfg.training.max_steps):
                continue
            prog = get_run_progress(r, cfg)
            remaining_frac = max(0.0, float(max_steps - prog["actual_steps"]) / float(max_steps))
            train_hours += per_run_hours * remaining_frac

    pending_evals = sum(1 for e in eval_runs if not is_eval_complete(e))
    eval_hours = (
        (float(pending_evals) * eval_sec_per_run / 3600.0)
        if eval_sec_per_run is not None
        else 0.0
    )

    return {
        "throughput_tokens_per_sec": round(tokens_per_sec, 2),
        "throughput_steps_per_sec": round(float(full_run_est["effective_steps_per_sec"]), 3),
        "throughput_unit": full_run_est["throughput_unit"],
        "estimation_basis": full_run_est["estimation_basis"],
        "throughput_source": source,
        "train_eta_hours": round(train_hours, 2),
        "eval_eta_hours": round(eval_hours, 2),
        "total_eta_hours": round(train_hours + eval_hours, 2),
        "has_eval_eta": eval_sec_per_run is not None,
    }


def _run_pending_trains(
    train_runs: list[dict[str, Any]],
    config_path: str,
    max_steps: int,
) -> None:
    for r in train_runs:
        if is_training_complete(r, max_steps):
            print(f"[SKIP] Train {r['run_id']} already complete.")
            continue
        print(f"[RUN] Train {r['run_id']}...")
        subprocess.run(
            [sys.executable, "scripts/run_experiment.py", "--config", config_path, "--mode", "train", "--id", r["run_id"]],
            check=True,
        )


def _run_pending_evals(
    eval_runs: list[dict[str, Any]],
    config_path: str,
    *,
    train_runs_by_id: dict[str, dict[str, Any]] | None = None,
    max_steps: int | None = None,
    warn_missing: bool = True,
    quiet_skip: bool = False,
) -> None:
    for e in eval_runs:
        if is_eval_complete(e):
            if not quiet_skip:
                print(f"[SKIP] Eval {e['eval_id']} already complete.")
            continue
        if train_runs_by_id is not None and max_steps is not None:
            train_run = train_runs_by_id.get(e["train_run_id"])
            if train_run is None or not is_training_complete(train_run, max_steps):
                if warn_missing:
                    print(
                        f"[WAIT] Eval {e['eval_id']} waiting for complete training run "
                        f"{e['train_run_id']}."
                    )
                continue
        if not Path(e["checkpoint_path"]).exists():
            if warn_missing:
                print(f"[WAIT] Eval {e['eval_id']} missing checkpoint {e['checkpoint_path']}.")
            continue
        print(f"[RUN] Eval {e['eval_id']}...")
        subprocess.run(
            [sys.executable, "scripts/run_experiment.py", "--config", config_path, "--mode", "eval", "--id", e["eval_id"]],
            check=True,
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Resource-aware INDIC-MT experiment scheduler.")
    parser.add_argument("--config", type=str, default="configs/pilot.yaml")
    parser.add_argument("--execute", action="store_true", help="Actually execute pending runs.")
    parser.add_argument("--eval-only", action="store_true", help="Only run evaluations for completed checkpoints.")
    parser.add_argument(
        "--order",
        choices=["train-first", "eval-first"],
        default="train-first",
        help="Execution order: train-first (default) or eval-first.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow CPU training execution when CUDA is unavailable (only for tiny smoke runs).",
    )
    parser.add_argument("--languages", nargs="*", default=None, help="Optional language filter.")
    parser.add_argument(
        "--vocab-sizes",
        nargs="*",
        type=int,
        default=None,
        help="Optional vocabulary size filter (e.g., --vocab-sizes 8000 16000).",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    manifest = generate_experiment_manifest(cfg)

    train_runs = manifest["training_runs"]
    eval_runs = manifest["evaluation_runs"]
    validate_experiment_isolation(cfg, train_runs, eval_runs)

    if args.languages:
        train_runs = [r for r in train_runs if r["language"] in args.languages]
        eval_runs = [r for r in eval_runs if r["language"] in args.languages]
    if args.vocab_sizes:
        vocab_set = set(args.vocab_sizes)
        train_runs = [r for r in train_runs if int(r["vocab_size"]) in vocab_set]
        eval_runs = [r for r in eval_runs if int(r["vocab_size"]) in vocab_set]

    completed_train = sum(is_training_complete(r, cfg.training.max_steps) for r in train_runs)
    completed_eval = sum(is_eval_complete(r) for r in eval_runs)
    progress_rows = [get_run_progress(r, cfg) for r in train_runs]
    total_actual_steps = sum(p["actual_steps"] for p in progress_rows)
    total_actual_tokens = sum(p["actual_tokens"] for p in progress_rows)
    total_target_steps = len(train_runs) * int(cfg.training.max_steps)

    eta = compute_scheduler_eta(cfg, train_runs, eval_runs, eval_only=args.eval_only)
    eval_eta_str = f"{eta['eval_eta_hours']:.2f}h" if eta["has_eval_eta"] else "n/a"

    print(
        f"Scheduler status ({cfg.name}, order={args.order}): "
        f"Training {completed_train}/{len(train_runs)} complete | "
        f"Evaluation {completed_eval}/{len(eval_runs)} complete | "
        f"actual_steps={total_actual_steps}/{total_target_steps} | "
        f"actual_tokens={total_actual_tokens:,}"
    )
    print(
        f"ETA: train ~{eta['train_eta_hours']:.2f}h | eval ~{eval_eta_str} | "
        f"total ~{eta['total_eta_hours']:.2f}h "
        f"(throughput={eta['throughput_tokens_per_sec']:.1f} tok/s from {eta['throughput_source']})"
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

    train_runs_by_id = {r["run_id"]: r for r in train_runs}
    if args.order == "eval-first":
        _run_pending_evals(
            eval_runs,
            args.config,
            train_runs_by_id=train_runs_by_id,
            max_steps=cfg.training.max_steps,
            warn_missing=args.eval_only,
            quiet_skip=False,
        )
        if not args.eval_only:
            _run_pending_trains(train_runs, args.config, cfg.training.max_steps)
            _run_pending_evals(
                eval_runs,
                args.config,
                train_runs_by_id=train_runs_by_id,
                max_steps=cfg.training.max_steps,
                warn_missing=True,
                quiet_skip=True,
            )
    else:
        if not args.eval_only:
            _run_pending_trains(train_runs, args.config, cfg.training.max_steps)
        _run_pending_evals(
            eval_runs,
            args.config,
            train_runs_by_id=train_runs_by_id,
            max_steps=cfg.training.max_steps,
            warn_missing=True,
            quiet_skip=False,
        )


if __name__ == "__main__":
    main()
