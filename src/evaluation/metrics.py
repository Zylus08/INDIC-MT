"""Evaluation metrics for INDIC-MT: corpus BLEU, chrF++, sentence diagnostics, and fertility."""

from __future__ import annotations

from typing import Any

import sacrebleu
from sacrebleu.metrics import BLEU, CHRF


def _validate_parallel_texts(hypotheses: list[str], references: list[str]) -> None:
    if len(hypotheses) != len(references):
        raise ValueError(
            f"Length mismatch: {len(hypotheses)} hypotheses vs {len(references)} references."
        )
    if not hypotheses:
        raise ValueError("hypotheses and references must be non-empty.")


def compute_corpus_bleu(hypotheses: list[str], references: list[str]) -> dict[str, Any]:
    """Compute corpus-level SacreBLEU score and signature.

    Args:
        hypotheses: List of system hypothesis strings.
        references: List of reference translation strings.

    Returns:
        Dictionary containing ``score``, ``signature``, ``bp``, and ``precisions``.
    """
    _validate_parallel_texts(hypotheses, references)
    metric = BLEU()
    result = metric.corpus_score(hypotheses, [references])
    return {
        "score": float(result.score),
        "signature": str(metric.get_signature()),
        "bp": float(result.bp),
        "precisions": [float(p) for p in result.precisions],
    }


def compute_corpus_chrfpp(hypotheses: list[str], references: list[str]) -> dict[str, Any]:
    """Compute corpus-level chrF++ (word_order=2) score and signature.

    Args:
        hypotheses: List of system hypothesis strings.
        references: List of reference translation strings.

    Returns:
        Dictionary containing ``score`` and ``signature``.
    """
    _validate_parallel_texts(hypotheses, references)
    metric = CHRF(word_order=2)
    result = metric.corpus_score(hypotheses, [references])
    return {
        "score": float(result.score),
        "signature": str(metric.get_signature()),
    }


def compute_sentence_diagnostics(
    hypotheses: list[str], references: list[str]
) -> list[dict[str, float]]:
    """Compute sentence-level BLEU and chrF++ diagnostics for each pair.

    Args:
        hypotheses: List of system hypothesis strings.
        references: List of reference translation strings.

    Returns:
        List of dicts with ``sentence_bleu`` and ``sentence_chrfpp`` floats.
    """
    if len(hypotheses) != len(references):
        raise ValueError(
            f"Length mismatch: {len(hypotheses)} hypotheses vs {len(references)} references."
        )
    diagnostics: list[dict[str, float]] = []
    for hyp, ref in zip(hypotheses, references):
        s_bleu = sacrebleu.sentence_bleu(hyp, [ref]).score
        s_chrf = sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score
        diagnostics.append(
            {
                "sentence_bleu": float(s_bleu),
                "sentence_chrfpp": float(s_chrf),
            }
        )
    return diagnostics


def compute_text_fertility(token_counts: list[int], texts: list[str]) -> float:
    """Compute subword fertility: total subword tokens / total whitespace-delimited words.

    Args:
        token_counts: Number of subword tokens for each text.
        texts: Corresponding raw/normalized text strings.

    Returns:
        Fertility ratio as a float (0.0 if total word count is zero).
    """
    if len(token_counts) != len(texts):
        raise ValueError(
            f"Length mismatch: {len(token_counts)} token_counts vs {len(texts)} texts."
        )
    total_tokens = sum(token_counts)
    total_words = sum(len(text.split()) for text in texts)
    if total_words == 0:
        return 0.0
    return float(total_tokens / total_words)
