"""Deterministic test-time BPE-dropout perturbation and fertility metrics."""

from __future__ import annotations

import random
import unicodedata

from src.tokenization.bpe_tokenizer import SubwordTokenizer


def generate_perturbed_corpus(
    texts: list[str],
    tokenizer: SubwordTokenizer,
    dropout_p: float = 0.1,
    seed: int = 42,
) -> list[list[int]]:
    """Generate reproducible test-time perturbed token ID sequences.

    Each sentence is encoded with a deterministically derived per-sentence seed
    and verified to round-trip exactly to its NFC-normalized source string.
    """
    rng = random.Random(seed)
    perturbed_sequences: list[list[int]] = []

    for idx, text in enumerate(texts):
        sentence_seed = rng.randrange(0, 2**31)
        ids = tokenizer.encode(text, dropout_p=dropout_p, seed=sentence_seed)

        expected_nfc = unicodedata.normalize("NFC", text)
        decoded = tokenizer.decode(ids, skip_special_tokens=True)
        assert decoded == expected_nfc, (
            f"NFC round-trip mismatch at sentence {idx}: "
            f"expected {expected_nfc!r}, got {decoded!r}"
        )

        perturbed_sequences.append(ids)

    return perturbed_sequences


def compute_fertility(
    texts: list[str],
    tokenizer: SubwordTokenizer,
    dropout_p: float = 0.0,
    seed: int | None = None,
) -> dict[str, float]:
    """Compute subword fertility and segmentation variation metrics.

    Returns a dictionary containing:
      - ``fertility``: ``total_subwords / total_whitespace_words``
      - ``mean_subwords_per_sentence``: average subword length per sentence
      - ``segmentation_variation_rate``: fraction of sentences whose
        tokenization differs from canonical (``dropout_p=0.0``)
      - ``total_subwords``: total subword count
      - ``total_whitespace_words``: total whitespace-delimited word count
    """
    if not texts:
        return {
            "fertility": 0.0,
            "mean_subwords_per_sentence": 0.0,
            "segmentation_variation_rate": 0.0,
            "total_subwords": 0.0,
            "total_whitespace_words": 0.0,
        }

    rng = random.Random(seed) if seed is not None else None
    total_subwords = 0
    total_words = 0
    varied_count = 0

    for text in texts:
        normalized = unicodedata.normalize("NFC", text)
        total_words += len(normalized.split())

        canonical_ids = tokenizer.encode(text, dropout_p=0.0)
        if dropout_p == 0.0:
            ids = canonical_ids
        else:
            sentence_seed = rng.randrange(0, 2**31) if rng is not None else None
            ids = tokenizer.encode(text, dropout_p=dropout_p, seed=sentence_seed)
            if ids != canonical_ids:
                varied_count += 1

        total_subwords += len(ids)

    num_sentences = len(texts)
    return {
        "fertility": float(total_subwords / total_words) if total_words > 0 else 0.0,
        "mean_subwords_per_sentence": float(total_subwords / num_sentences),
        "segmentation_variation_rate": float(varied_count / num_sentences),
        "total_subwords": float(total_subwords),
        "total_whitespace_words": float(total_words),
    }
