"""Statistical analysis utilities for INDIC-MT experiments.

Implements:
- Exact condition comparisons from the experimental contract:
  - training_effect = B - A
  - canonical_robustness_loss = A - C
  - stochastic_robustness_loss = B - D
  - robustness_gain = (A - C) - (B - D)
- Language-wise (hi, ta, bn) and vocabulary-size (8000, 16000) comparisons.
- Paired sentence-level bootstrap confidence intervals (with explicit metadata
  noting that sentence-level bootstrap measures test-set sampling uncertainty
  only and is NOT a substitute for multi-seed training variance).
- Multi-seed training run aggregation (mean, std, min, max).
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Mapping, Sequence

from src.utils.config import CONDITION_MATRIX, LANGUAGE_METADATA

DEFAULT_LANGUAGES: tuple[str, ...] = tuple(LANGUAGE_METADATA.keys())
DEFAULT_VOCAB_SIZES: tuple[int, ...] = (8000, 16000)
DEFAULT_CONDITIONS: tuple[str, ...] = tuple(CONDITION_MATRIX.keys())


def _is_valid_number(value: Any) -> bool:
    """Return True if value is a finite real number (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _extract_numeric_score(value: Any) -> float | None:
    """Extract a finite float from a flat number or nested ``{'score': ...}`` mapping."""
    if isinstance(value, Mapping):
        value = value.get("score")
    if not _is_valid_number(value):
        return None
    return float(value)


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    """Compute arithmetic mean over finite non-None values, or None if empty."""
    valid = [float(v) for v in values if _is_valid_number(v)]
    if not valid:
        return None
    return sum(valid) / len(valid)


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated quantile q in [0, 1] on a non-empty sorted sequence."""
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def compute_condition_comparisons(
    scores_by_condition: Mapping[str, float | None],
) -> dict[str, float | None]:
    """Compute exact condition comparisons from the 2x2 experimental contract.

    Condition definitions:
      - A: canonical training, canonical inference
      - B: bpe_dropout training, canonical inference
      - C: canonical training, perturbed inference
      - D: bpe_dropout training, perturbed inference

    Comparisons:
      - training_effect = B - A
      - canonical_robustness_loss = A - C
      - stochastic_robustness_loss = B - D
      - robustness_gain = (A - C) - (B - D)

    Any comparison requiring a missing or non-finite condition score returns None.
    """
    a = scores_by_condition.get("A")
    b = scores_by_condition.get("B")
    c = scores_by_condition.get("C")
    d = scores_by_condition.get("D")

    a_val = float(a) if _is_valid_number(a) else None
    b_val = float(b) if _is_valid_number(b) else None
    c_val = float(c) if _is_valid_number(c) else None
    d_val = float(d) if _is_valid_number(d) else None

    training_effect = (
        b_val - a_val if (a_val is not None and b_val is not None) else None
    )
    canonical_loss = (
        a_val - c_val if (a_val is not None and c_val is not None) else None
    )
    stochastic_loss = (
        b_val - d_val if (b_val is not None and d_val is not None) else None
    )
    robustness_gain = (
        canonical_loss - stochastic_loss
        if (canonical_loss is not None and stochastic_loss is not None)
        else None
    )

    return {
        "training_effect": training_effect,
        "canonical_robustness_loss": canonical_loss,
        "stochastic_robustness_loss": stochastic_loss,
        "robustness_gain": robustness_gain,
    }


def _extract_metric_lookup(
    records: Sequence[Mapping[str, Any]],
    metric: str,
) -> dict[tuple[str, int, str], float]:
    """Index evaluation records by (language, vocab_size, condition) for a metric."""
    lookup: dict[tuple[str, int, str], list[float]] = {}
    for rec in records:
        lang = rec.get("language")
        vocab = rec.get("vocab_size")
        cond = rec.get("condition")
        score = _extract_numeric_score(rec.get(metric))
        if lang is None or vocab is None or cond is None or score is None:
            continue
        key = (str(lang), int(vocab), str(cond))
        lookup.setdefault(key, []).append(score)

    return {k: sum(vs) / len(vs) for k, vs in lookup.items()}


def compute_grouped_comparisons(
    records: Sequence[Mapping[str, Any]],
    metric: str = "bleu",
    languages: Sequence[str] = DEFAULT_LANGUAGES,
    vocab_sizes: Sequence[int] = DEFAULT_VOCAB_SIZES,
) -> dict[str, Any]:
    """Compute condition comparisons by (language, vocab_size), by language, and by vocab_size.

    Args:
        records: Sequence of evaluation metric dictionaries containing at least
            ``language``, ``vocab_size``, ``condition``, and ``metric``.
        metric: Metric key to compare (e.g. ``"bleu"`` or ``"chrf"``).
        languages: Language codes to include (default: ``("hi", "ta", "bn")``).
        vocab_sizes: Vocabulary sizes to include (default: ``(8000, 16000)``).

    Returns:
        Dictionary with keys:
        - ``metric``: metric name
        - ``by_language_vocab``: nested dict ``[lang][vocab_size]`` with ``scores`` and ``comparisons``
        - ``by_language``: dict ``[lang]`` with mean ``scores`` across vocab sizes and ``comparisons``
        - ``by_vocab_size``: dict ``[vocab_size]`` with mean ``scores`` across languages and ``comparisons``
    """
    lookup = _extract_metric_lookup(records, metric)

    by_language_vocab: dict[str, dict[int, dict[str, Any]]] = {}
    for lang in languages:
        by_language_vocab[lang] = {}
        for vocab in vocab_sizes:
            cond_scores: dict[str, float | None] = {
                cond: lookup.get((lang, int(vocab), cond))
                for cond in DEFAULT_CONDITIONS
            }
            by_language_vocab[lang][int(vocab)] = {
                "scores": cond_scores,
                "comparisons": compute_condition_comparisons(cond_scores),
            }

    by_language: dict[str, dict[str, Any]] = {}
    for lang in languages:
        cond_scores = {
            cond: _mean_or_none(
                [by_language_vocab[lang][int(v)]["scores"][cond] for v in vocab_sizes]
            )
            for cond in DEFAULT_CONDITIONS
        }
        by_language[lang] = {
            "scores": cond_scores,
            "comparisons": compute_condition_comparisons(cond_scores),
        }

    by_vocab_size: dict[int, dict[str, Any]] = {}
    for vocab in vocab_sizes:
        v_int = int(vocab)
        cond_scores = {
            cond: _mean_or_none(
                [by_language_vocab[lang][v_int]["scores"][cond] for lang in languages]
            )
            for cond in DEFAULT_CONDITIONS
        }
        by_vocab_size[v_int] = {
            "scores": cond_scores,
            "comparisons": compute_condition_comparisons(cond_scores),
        }

    return {
        "metric": metric,
        "by_language_vocab": by_language_vocab,
        "by_language": by_language,
        "by_vocab_size": by_vocab_size,
    }


def paired_bootstrap_ci(
    scores_x: list[float],
    scores_y: list[float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired sentence-level bootstrap confidence interval for mean(x - y).

    IMPORTANT STATISTICAL NOTE:
        Sentence-level paired bootstrap confidence intervals measure **test-set
        sampling uncertainty** for fixed trained checkpoints. They are **NOT** a
        substitute for multi-seed training variance (run-to-run variance across
        random initializations and data-order/BPE-dropout seeds).

    Args:
        scores_x: Per-sentence scores for system/condition X.
        scores_y: Per-sentence scores for system/condition Y (paired 1-to-1 with X).
        n_resamples: Number of bootstrap resamples (must be >= 1).
        alpha: Significance level in (0, 1) for a (1 - alpha) two-sided CI.
        seed: Deterministic PRNG seed for resampling.

    Returns:
        Dictionary containing:
        - ``mean_diff`` (float): Observed mean of ``x - y``.
        - ``ci_low`` (float): Lower bound of the ``1 - alpha`` bootstrap CI.
        - ``ci_high`` (float): Upper bound of the ``1 - alpha`` bootstrap CI.
        - ``p_value`` (float): Two-sided bootstrap p-value testing H0: mean(x - y) == 0.
        - ``metadata`` (dict): Resampling parameters and explicit scope warning.
    """
    if len(scores_x) != len(scores_y):
        raise ValueError(
            f"Paired scores must have equal length, got {len(scores_x)} and {len(scores_y)}."
        )
    if len(scores_x) == 0:
        raise ValueError("Paired scores must be non-empty.")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

    n = len(scores_x)
    diffs = [float(x) - float(y) for x, y in zip(scores_x, scores_y)]
    observed_mean = sum(diffs) / n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += diffs[rng.randrange(n)]
        boot_means.append(sample_sum / n)

    boot_means.sort()
    ci_low = _quantile(boot_means, alpha / 2.0)
    ci_high = _quantile(boot_means, 1.0 - alpha / 2.0)

    le_zero = sum(1 for m in boot_means if m <= 0.0) / n_resamples
    ge_zero = sum(1 for m in boot_means if m >= 0.0) / n_resamples
    p_value = min(1.0, 2.0 * min(le_zero, ge_zero))

    return {
        "mean_diff": float(observed_mean),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": float(p_value),
        "metadata": {
            "n_samples": n,
            "n_resamples": n_resamples,
            "alpha": alpha,
            "seed": seed,
            "uncertainty_scope": "test_set_sampling_only",
            "warning": (
                "Sentence-level bootstrap CI measures test-set sampling uncertainty "
                "and is NOT a substitute for multi-seed training variance."
            ),
        },
    }


def aggregate_seed_runs(
    run_metrics: list[dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Aggregate metric dictionaries across multiple training seeds.

    Args:
        run_metrics: List of metric dictionaries, one per training seed.

    Returns:
        Mapping from metric name to ``{"mean": ..., "std": ..., "min": ..., "max": ...}``.
        For a single seed run, ``std`` is ``0.0``; for >= 2 runs, sample standard
        deviation (``ddof=1``) is reported.
    """
    if not run_metrics:
        return {}

    grouped: dict[str, list[float]] = {}
    for run in run_metrics:
        for key, value in run.items():
            if _is_valid_number(value):
                grouped.setdefault(key, []).append(float(value))

    summary: dict[str, dict[str, float]] = {}
    for key, values in grouped.items():
        n = len(values)
        mean_val = sum(values) / n
        std_val = statistics.stdev(values) if n >= 2 else 0.0
        summary[key] = {
            "mean": float(mean_val),
            "std": float(std_val),
            "min": float(min(values)),
            "max": float(max(values)),
        }
    return summary
