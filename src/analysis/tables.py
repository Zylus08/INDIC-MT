"""Markdown and CSV table builders for INDIC-MT report Tables 4.3.1 and 4.3.2.

All missing, unexecuted, or non-finite run entries are explicitly marked as
``PENDING`` so that scores are never fabricated or silently omitted.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.analysis.stats import (
    DEFAULT_CONDITIONS,
    DEFAULT_LANGUAGES,
    DEFAULT_VOCAB_SIZES,
    _extract_numeric_score,
)
from src.utils.config import LANGUAGE_METADATA

PENDING_TOKEN = "PENDING"

TABLE_4_3_1_HEADERS: list[str] = [
    "Language",
    "Vocab Size",
    "Cond A (BLEU)",
    "Cond A (chrF++)",
    "Cond B (BLEU)",
    "Cond B (chrF++)",
    "Cond C (BLEU)",
    "Cond C (chrF++)",
    "Cond D (BLEU)",
    "Cond D (chrF++)",
]

TABLE_4_3_2_HEADERS: list[str] = [
    "Language",
    "Vocab Size",
    "Canonical Fertility",
    "BPE-Dropout Fertility",
    "Test Perturbation Fertility",
]


def _format_score(value: Any, precision: int) -> str:
    """Format a finite numeric score (flat or ``{'score': ...}``) or return PENDING_TOKEN."""
    score = _extract_numeric_score(value)
    if score is None:
        return PENDING_TOKEN
    return f"{score:.{precision}f}"


def _format_language(lang: str) -> str:
    """Return display label for a language code."""
    meta = LANGUAGE_METADATA.get(lang)
    if meta is not None:
        return f"{meta['name']} ({lang})"
    return lang


def _rows_to_markdown(headers: Sequence[str], rows: Sequence[Mapping[str, str]]) -> str:
    """Render structured row dicts as a GitHub-flavored Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        cells = [str(row.get(h, PENDING_TOKEN)) for h in headers]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _rows_to_csv(headers: Sequence[str], rows: Sequence[Mapping[str, str]]) -> str:
    """Render structured row dicts as RFC-4180 CSV text."""
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(headers), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({h: row.get(h, PENDING_TOKEN) for h in headers})
    return buf.getvalue()


def _normalize_quality_metrics(
    metrics: Mapping[tuple[str, int, str], Mapping[str, Any]]
    | Sequence[Mapping[str, Any]]
    | None,
) -> dict[tuple[str, int, str], Mapping[str, Any]]:
    """Normalize Table 4.3.1 input into a (language, vocab_size, condition) lookup."""
    if metrics is None:
        return {}
    if isinstance(metrics, Mapping):
        return {
            (str(k[0]), int(k[1]), str(k[2])): v
            for k, v in metrics.items()
        }
    lookup: dict[tuple[str, int, str], Mapping[str, Any]] = {}
    for rec in metrics:
        lang = rec.get("language")
        vocab = rec.get("vocab_size")
        cond = rec.get("condition")
        if lang is None or vocab is None or cond is None:
            continue
        lookup[(str(lang), int(vocab), str(cond))] = rec
    return lookup


def _extract_chrf(entry: Mapping[str, Any]) -> Any:
    """Extract chrF++ score from common key variants."""
    for key in ("chrf++", "chrfpp", "chrf", "chrf2"):
        if key in entry and entry[key] is not None:
            return entry[key]
    return None


def build_table_4_3_1_rows(
    metrics: Mapping[tuple[str, int, str], Mapping[str, Any]]
    | Sequence[Mapping[str, Any]]
    | None = None,
    languages: Sequence[str] = DEFAULT_LANGUAGES,
    vocab_sizes: Sequence[int] = DEFAULT_VOCAB_SIZES,
    precision: int = 2,
) -> list[dict[str, str]]:
    """Build rows for Table 4.3.1 (BLEU & chrF++ across Conditions A-D).

    Missing runs or missing metric values are explicitly marked as ``PENDING``.
    """
    lookup = _normalize_quality_metrics(metrics)
    rows: list[dict[str, str]] = []

    for lang in languages:
        for vocab in vocab_sizes:
            v_int = int(vocab)
            row: dict[str, str] = {
                "Language": _format_language(lang),
                "Vocab Size": str(v_int),
            }
            for cond in DEFAULT_CONDITIONS:
                entry = lookup.get((lang, v_int, cond), {})
                row[f"Cond {cond} (BLEU)"] = _format_score(entry.get("bleu"), precision)
                row[f"Cond {cond} (chrF++)"] = _format_score(
                    _extract_chrf(entry), precision
                )
            rows.append(row)

    return rows


def format_table_4_3_1_markdown(
    metrics: Mapping[tuple[str, int, str], Mapping[str, Any]]
    | Sequence[Mapping[str, Any]]
    | None = None,
    languages: Sequence[str] = DEFAULT_LANGUAGES,
    vocab_sizes: Sequence[int] = DEFAULT_VOCAB_SIZES,
    precision: int = 2,
) -> str:
    """Format Table 4.3.1 (BLEU & chrF++ across A-D) as a Markdown table."""
    rows = build_table_4_3_1_rows(
        metrics=metrics,
        languages=languages,
        vocab_sizes=vocab_sizes,
        precision=precision,
    )
    return _rows_to_markdown(TABLE_4_3_1_HEADERS, rows)


def format_table_4_3_1_csv(
    metrics: Mapping[tuple[str, int, str], Mapping[str, Any]]
    | Sequence[Mapping[str, Any]]
    | None = None,
    languages: Sequence[str] = DEFAULT_LANGUAGES,
    vocab_sizes: Sequence[int] = DEFAULT_VOCAB_SIZES,
    precision: int = 2,
) -> str:
    """Format Table 4.3.1 (BLEU & chrF++ across A-D) as CSV."""
    rows = build_table_4_3_1_rows(
        metrics=metrics,
        languages=languages,
        vocab_sizes=vocab_sizes,
        precision=precision,
    )
    return _rows_to_csv(TABLE_4_3_1_HEADERS, rows)


def _normalize_fertility_stats(
    fertility_stats: Mapping[tuple[str, int], Mapping[str, Any]]
    | Sequence[Mapping[str, Any]]
    | None,
) -> dict[tuple[str, int], dict[str, Any]]:
    """Normalize Table 4.3.2 input into a (language, vocab_size) lookup."""
    if fertility_stats is None:
        return {}
    if isinstance(fertility_stats, Mapping):
        return {
            (str(k[0]), int(k[1])): dict(v)
            for k, v in fertility_stats.items()
        }

    lookup: dict[tuple[str, int], dict[str, Any]] = {}
    for rec in fertility_stats:
        lang = rec.get("language")
        vocab = rec.get("vocab_size")
        if lang is None or vocab is None:
            continue
        key = (str(lang), int(vocab))
        bucket = lookup.setdefault(key, {})

        mode = rec.get("mode")
        if mode is not None and "fertility" in rec:
            bucket[str(mode)] = rec["fertility"]
        for field in (
            "canonical",
            "canonical_fertility",
            "bpe_dropout",
            "bpe_dropout_fertility",
            "perturbed",
            "test_perturbation",
            "perturbed_fertility",
        ):
            if field in rec and rec[field] is not None:
                bucket[field] = rec[field]
    return lookup


def _pick_first_present(entry: Mapping[str, Any], keys: Sequence[str]) -> Any:
    """Return the first non-None value found among candidate keys."""
    for key in keys:
        if key in entry and entry[key] is not None:
            return entry[key]
    return None


def build_table_4_3_2_rows(
    fertility_stats: Mapping[tuple[str, int], Mapping[str, Any]]
    | Sequence[Mapping[str, Any]]
    | None = None,
    languages: Sequence[str] = DEFAULT_LANGUAGES,
    vocab_sizes: Sequence[int] = DEFAULT_VOCAB_SIZES,
    precision: int = 3,
) -> list[dict[str, str]]:
    """Build rows for Table 4.3.2 (Fertility across canonical, BPE-dropout, test perturbation).

    Missing runs or missing fertility values are explicitly marked as ``PENDING``.
    """
    lookup = _normalize_fertility_stats(fertility_stats)
    rows: list[dict[str, str]] = []

    for lang in languages:
        for vocab in vocab_sizes:
            v_int = int(vocab)
            entry = lookup.get((lang, v_int), {})
            canonical_val = _pick_first_present(
                entry, ("canonical", "canonical_fertility")
            )
            dropout_val = _pick_first_present(
                entry, ("bpe_dropout", "bpe_dropout_fertility")
            )
            perturbed_val = _pick_first_present(
                entry, ("perturbed", "test_perturbation", "perturbed_fertility")
            )
            rows.append(
                {
                    "Language": _format_language(lang),
                    "Vocab Size": str(v_int),
                    "Canonical Fertility": _format_score(canonical_val, precision),
                    "BPE-Dropout Fertility": _format_score(dropout_val, precision),
                    "Test Perturbation Fertility": _format_score(
                        perturbed_val, precision
                    ),
                }
            )

    return rows


def format_table_4_3_2_markdown(
    fertility_stats: Mapping[tuple[str, int], Mapping[str, Any]]
    | Sequence[Mapping[str, Any]]
    | None = None,
    languages: Sequence[str] = DEFAULT_LANGUAGES,
    vocab_sizes: Sequence[int] = DEFAULT_VOCAB_SIZES,
    precision: int = 3,
) -> str:
    """Format Table 4.3.2 (Fertility) as a Markdown table."""
    rows = build_table_4_3_2_rows(
        fertility_stats=fertility_stats,
        languages=languages,
        vocab_sizes=vocab_sizes,
        precision=precision,
    )
    return _rows_to_markdown(TABLE_4_3_2_HEADERS, rows)


def format_table_4_3_2_csv(
    fertility_stats: Mapping[tuple[str, int], Mapping[str, Any]]
    | Sequence[Mapping[str, Any]]
    | None = None,
    languages: Sequence[str] = DEFAULT_LANGUAGES,
    vocab_sizes: Sequence[int] = DEFAULT_VOCAB_SIZES,
    precision: int = 3,
) -> str:
    """Format Table 4.3.2 (Fertility) as CSV."""
    rows = build_table_4_3_2_rows(
        fertility_stats=fertility_stats,
        languages=languages,
        vocab_sizes=vocab_sizes,
        precision=precision,
    )
    return _rows_to_csv(TABLE_4_3_2_HEADERS, rows)


def write_all_tables(
    output_dir: str | Path,
    metrics: Mapping[tuple[str, int, str], Mapping[str, Any]]
    | Sequence[Mapping[str, Any]]
    | None = None,
    fertility_stats: Mapping[tuple[str, int], Mapping[str, Any]]
    | Sequence[Mapping[str, Any]]
    | None = None,
) -> dict[str, Path]:
    """Write Tables 4.3.1 and 4.3.2 in both Markdown and CSV formats."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths = {
        "table_4_3_1_md": out / "table_4_3_1.md",
        "table_4_3_1_csv": out / "table_4_3_1.csv",
        "table_4_3_2_md": out / "table_4_3_2.md",
        "table_4_3_2_csv": out / "table_4_3_2.csv",
    }
    paths["table_4_3_1_md"].write_text(
        format_table_4_3_1_markdown(metrics), encoding="utf-8"
    )
    paths["table_4_3_1_csv"].write_text(
        format_table_4_3_1_csv(metrics), encoding="utf-8"
    )
    paths["table_4_3_2_md"].write_text(
        format_table_4_3_2_markdown(fertility_stats), encoding="utf-8"
    )
    paths["table_4_3_2_csv"].write_text(
        format_table_4_3_2_csv(fertility_stats), encoding="utf-8"
    )
    return paths
