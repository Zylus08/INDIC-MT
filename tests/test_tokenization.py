"""Unit tests for shared BPE tokenization, BPE-dropout, and fertility metrics."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

from src.tokenization.bpe_tokenizer import (
    SubwordTokenizer,
    compute_tokenizer_fingerprint,
    train_bpe_tokenizer,
)
from src.tokenization.perturbation import compute_fertility, generate_perturbed_corpus
from src.utils.config import TokenizerConfig


MULTILINGUAL_SENTENCES = [
    # English
    "Machine translation models benefit from subword regularization during training.",
    "Robustness to tokenization perturbations improves generalization across scripts.",
    "Neural sequence-to-sequence architectures share source and target vocabularies.",
    # Hindi (Devanagari)
    "मशीन अनुवाद मॉडल प्रशिक्षण के दौरान उपशब्द नियमितीकरण से लाभ उठाते हैं।",
    "टोकननाइजेशन में बदलाव के प्रति मजबूती विभिन्न लिपियों में सामान्यीकरण को बेहतर बनाती है।",
    "भारत में बहुभाषी संचार के लिए सटीक अनुवाद अत्यंत आवश्यक है।",
    # Tamil
    "இயந்திர மொழிபெயர்ப்பு மாதிரிகள் பயிற்சியின் போது துணைச்சொல் ஒழுங்குபடுத்தலால் பயனடைகின்றன.",
    "பல்வேறு மொழிகளில் துல்லியமான மொழிபெயர்ப்பு மிகவும் முக்கியமானது.",
    "நரம்பியல் வலையமைப்புகள் எழுத்துருக்களுக்கு இடையே பொதுமைப்படுத்தலை மேம்படுத்துகின்றன.",
    # Bengali
    "মেশিন অনুবাদ মডেলগুলি প্রশিক্ষণের সময় সাবওয়ার্ড নিয়মিতকরণ থেকে উপকৃত হয়।",
    "বিভিন্ন লিপিতে সাধারণীকরণ উন্নত করতে টোকেনাইজেশন স্থিতিস্থাপকতা সাহায্য করে।",
    "বহুভাষিক যোগাযোগের জন্য নির্ভুল অনুবাদ অত্যন্ত গুরুত্বপূর্ণ।",
]


def _build_training_corpus() -> list[str]:
    """Build a synthetic multilingual corpus with enough diversity for BPE merges."""
    corpus: list[str] = []
    for _ in range(15):
        corpus.extend(MULTILINGUAL_SENTENCES)
    # Add extra synthetic combinations to ensure rich merge tables
    for i in range(50):
        corpus.append(f"Sentence number {i}: translation evaluation and subword segmentation.")
        corpus.append(f"वाक्य संख्या {i}: अनुवाद मूल्यांकन और उपशब्द विभाजन।")
        corpus.append(f"வாக்கியம் எண் {i}: மொழிபெயர்ப்பு மதிப்பீடு மற்றும் துணைச்சொல் பிரிவு.")
        corpus.append(f"বাক্য নম্বর {i}: অনুবাদ মূল্যায়ন এবং সাবওয়ার্ড বিভাজন।")
    return corpus


@pytest.mark.parametrize("target_vocab_size", [8000, 16000])
def test_train_bpe_tokenizer_8k_and_16k(tmp_path: Path, target_vocab_size: int) -> None:
    """Verify training saves all artifacts and respects special tokens and vocab bounds."""
    cfg = TokenizerConfig(vocab_sizes=[target_vocab_size], min_frequency=2)
    out_dir = tmp_path / f"tok_v{target_vocab_size}"
    corpus = _build_training_corpus()

    saved_dir = train_bpe_tokenizer(
        texts=corpus,
        vocab_size=target_vocab_size,
        output_dir=out_dir,
        cfg=cfg,
    )

    assert saved_dir == out_dir
    for filename in ("vocab.json", "merges.txt", "tokenizer.json", "meta.json"):
        assert (out_dir / filename).exists(), f"Missing {filename}"

    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["requested_vocab_size"] == target_vocab_size
    assert meta["special_tokens"] == cfg.special_tokens
    assert meta["seed"] == cfg.perturbation_seed
    assert meta["normalization"] == "NFC"

    tok = SubwordTokenizer(out_dir)
    assert tok.vocab_size <= target_vocab_size
    assert tok.vocab_size == meta["actual_vocab_size"]
    assert tok.pad_id == tok.vocab["<pad>"]
    assert tok.bos_id == tok.vocab["<bos>"]
    assert tok.eos_id == tok.vocab["<eos>"]
    assert tok.unk_id == tok.vocab["<unk>"]


@pytest.fixture(scope="module")
def trained_tokenizer(tmp_path_factory: pytest.TempPathFactory) -> SubwordTokenizer:
    """Train a shared multilingual BPE tokenizer once for encoding/perturbation tests."""
    out_dir = tmp_path_factory.mktemp("shared_bpe")
    cfg = TokenizerConfig(vocab_sizes=[8000], min_frequency=1, dropout_p=0.1)
    train_bpe_tokenizer(
        texts=_build_training_corpus(),
        vocab_size=8000,
        output_dir=out_dir,
        cfg=cfg,
    )
    return SubwordTokenizer(out_dir)


def test_canonical_encoding_is_deterministic_and_nfc_exact(
    trained_tokenizer: SubwordTokenizer,
) -> None:
    """Canonical encoding must be 100% deterministic and reconstruct NFC(text)."""
    for sentence in MULTILINGUAL_SENTENCES:
        ids_1 = trained_tokenizer.encode(sentence, dropout_p=0.0)
        ids_2 = trained_tokenizer.encode(sentence, dropout_p=0.0)
        assert ids_1 == ids_2
        assert len(ids_1) > 0

        decoded = trained_tokenizer.decode(ids_1, skip_special_tokens=True)
        assert decoded == unicodedata.normalize("NFC", sentence)

    # Verify NFD input (Bengali 'য়' decomposes in NFD and recomposes in NFC) round-trips to NFC
    nfd_bengali = unicodedata.normalize("NFD", "মেশিন অনুবাদ উপকৃত হয়।")
    ids = trained_tokenizer.encode(nfd_bengali, dropout_p=0.0)
    assert trained_tokenizer.decode(ids, skip_special_tokens=True) == unicodedata.normalize(
        "NFC", nfd_bengali
    )


def test_identical_vocab_and_merges_across_canonical_and_dropout(
    trained_tokenizer: SubwordTokenizer,
) -> None:
    """Canonical and dropout modes must use the exact same vocabulary and merges."""
    reloaded = SubwordTokenizer.from_dir(trained_tokenizer.tokenizer_dir)
    assert reloaded.vocab == trained_tokenizer.vocab
    assert reloaded.merges == trained_tokenizer.merges

    for sentence in MULTILINGUAL_SENTENCES:
        canonical_ids = trained_tokenizer.encode(sentence, dropout_p=0.0)
        dropped_ids = trained_tokenizer.encode(sentence, dropout_p=0.1, seed=42)
        assert all(0 <= idx < trained_tokenizer.vocab_size for idx in canonical_ids)
        assert all(0 <= idx < trained_tokenizer.vocab_size for idx in dropped_ids)


def test_stochastic_and_seeded_dropout_encoding(
    trained_tokenizer: SubwordTokenizer,
) -> None:
    """Dropout p=0.1 should vary stochastically, be reproducible with seed, and round-trip."""
    long_sentence = (
        "Machine translation models benefit from subword regularization during training "
        "and भारतीय भाषाओं में मशीनी अनुवाद के लिए यह अत्यंत उपयोगी है।"
    )

    # Seeded dropout is deterministic
    seeded_1 = trained_tokenizer.encode(long_sentence, dropout_p=0.1, seed=42)
    seeded_2 = trained_tokenizer.encode(long_sentence, dropout_p=0.1, seed=42)
    seeded_other = trained_tokenizer.encode(long_sentence, dropout_p=0.1, seed=99)
    assert seeded_1 == seeded_2
    assert seeded_1 != seeded_other

    # Unseeded HF dropout is stochastic across repeated draws
    draws = {
        tuple(trained_tokenizer.encode(long_sentence, dropout_p=0.1, seed=None))
        for _ in range(10)
    }
    assert len(draws) > 1

    # Exact NFC round-trip for all multilingual sentences under dropout
    for sentence in MULTILINGUAL_SENTENCES:
        pieces = trained_tokenizer.encode_pieces(sentence, dropout_p=0.1, seed=7)
        ids = trained_tokenizer.encode(sentence, dropout_p=0.1, seed=7)
        assert len(pieces) == len(ids)
        assert trained_tokenizer.decode(ids, skip_special_tokens=True) == unicodedata.normalize(
            "NFC", sentence
        )
        # Unseeded HF dropout also round-trips exactly
        hf_ids = trained_tokenizer.encode(sentence, dropout_p=0.1, seed=None)
        assert trained_tokenizer.decode(hf_ids, skip_special_tokens=True) == unicodedata.normalize(
            "NFC", sentence
        )


def test_generate_perturbed_corpus_reproducibility(
    trained_tokenizer: SubwordTokenizer,
) -> None:
    """Perturbed corpus generation must be reproducible with a fixed seed."""
    perturbed_a = generate_perturbed_corpus(
        MULTILINGUAL_SENTENCES, trained_tokenizer, dropout_p=0.1, seed=42
    )
    perturbed_b = generate_perturbed_corpus(
        MULTILINGUAL_SENTENCES, trained_tokenizer, dropout_p=0.1, seed=42
    )
    perturbed_c = generate_perturbed_corpus(
        MULTILINGUAL_SENTENCES, trained_tokenizer, dropout_p=0.1, seed=123
    )

    assert perturbed_a == perturbed_b
    assert perturbed_a != perturbed_c
    assert len(perturbed_a) == len(MULTILINGUAL_SENTENCES)

    for text, ids in zip(MULTILINGUAL_SENTENCES, perturbed_a):
        assert trained_tokenizer.decode(ids, skip_special_tokens=True) == unicodedata.normalize(
            "NFC", text
        )


def test_compute_fertility_metrics(trained_tokenizer: SubwordTokenizer) -> None:
    """Fertility and segmentation variation rate behave as expected."""
    canon = compute_fertility(MULTILINGUAL_SENTENCES, trained_tokenizer, dropout_p=0.0)
    assert canon["segmentation_variation_rate"] == 0.0
    assert canon["fertility"] >= 1.0
    assert canon["mean_subwords_per_sentence"] > 0.0

    pert_1 = compute_fertility(
        MULTILINGUAL_SENTENCES, trained_tokenizer, dropout_p=0.1, seed=42
    )
    pert_2 = compute_fertility(
        MULTILINGUAL_SENTENCES, trained_tokenizer, dropout_p=0.1, seed=42
    )
    assert pert_1 == pert_2
    assert pert_1["segmentation_variation_rate"] > 0.0
    assert pert_1["fertility"] >= canon["fertility"]

    empty = compute_fertility([], trained_tokenizer, dropout_p=0.0)
    assert empty["fertility"] == 0.0
    assert empty["mean_subwords_per_sentence"] == 0.0
    assert empty["segmentation_variation_rate"] == 0.0


def test_invalid_dropout_raises(trained_tokenizer: SubwordTokenizer) -> None:
    """Out-of-range dropout_p must raise ValueError."""
    with pytest.raises(ValueError):
        trained_tokenizer.encode("hello", dropout_p=-0.1)
    with pytest.raises(ValueError):
        trained_tokenizer.encode("hello", dropout_p=1.5)


def test_byte_fallback_zero_unk_and_whitespace_roundtrip(
    trained_tokenizer: SubwordTokenizer,
) -> None:
    """OOV Unicode characters and leading/multiple spaces must produce 0 <unk> and exact NFC round-trip."""
    edge_cases = [
        " leading space in English",
        "  two leading spaces and trailing ",
        "   मशीन अनुवाद में अग्रणी स्थान",
        "OOV symbols: € — ñ © ™ ° ± × ÷ 🚀 日本語",
        "மாதிரி € — தமிழ் © 100%",
        "নমুনা € — বাংলা ™ 2026",
        unicodedata.normalize("NFD", " café € — বাংলায়"),
    ]

    for text in edge_cases:
        expected_nfc = unicodedata.normalize("NFC", text)

        canon_ids = trained_tokenizer.encode(text, dropout_p=0.0)
        assert trained_tokenizer.unk_id not in canon_ids
        assert trained_tokenizer.decode(canon_ids, skip_special_tokens=True) == expected_nfc

        seeded_ids = trained_tokenizer.encode(text, dropout_p=0.1, seed=42)
        assert trained_tokenizer.unk_id not in seeded_ids
        assert trained_tokenizer.decode(seeded_ids, skip_special_tokens=True) == expected_nfc

        hf_ids = trained_tokenizer.encode(text, dropout_p=0.1, seed=None)
        assert trained_tokenizer.unk_id not in hf_ids
        assert trained_tokenizer.decode(hf_ids, skip_special_tokens=True) == expected_nfc

    perturbed = generate_perturbed_corpus(
        edge_cases, trained_tokenizer, dropout_p=0.1, seed=42
    )
    assert len(perturbed) == len(edge_cases)
    assert all(trained_tokenizer.unk_id not in seq for seq in perturbed)


def test_compute_tokenizer_fingerprint_determinism(tmp_path: Path) -> None:
    """Fingerprint must be deterministic SHA-256 and ignore mutable meta fields."""
    cfg = TokenizerConfig(vocab_sizes=[500], min_frequency=1)
    out_dir = tmp_path / "tok_fp"
    train_bpe_tokenizer(
        texts=_build_training_corpus(),
        vocab_size=500,
        output_dir=out_dir,
        cfg=cfg,
    )

    fp1 = compute_tokenizer_fingerprint(out_dir)
    fp2 = compute_tokenizer_fingerprint(out_dir)
    assert fp1 == fp2
    assert len(fp1) == 64
    assert all(c in "0123456789abcdef" for c in fp1)

    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["fingerprint"] == fp1

    tok = SubwordTokenizer(out_dir)
    assert tok.fingerprint == fp1
    tok.verify_compatibility(fp1)

    # Adding/modifying mutable metadata fields must not change the fingerprint
    meta["created_at"] = "2026-11-28T00:00:00Z"
    meta["fingerprint"] = "stale-or-placeholder"
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    assert compute_tokenizer_fingerprint(out_dir) == fp1


def test_same_vocab_size_different_mapping_distinct_fingerprints(tmp_path: Path) -> None:
    """Two vocab_size=500 tokenizers with different token-ID mappings must have distinct fingerprints."""
    cfg = TokenizerConfig(vocab_sizes=[500], min_frequency=1)

    corpus_a = [
        f"alpha beta gamma delta sentence {i} नमस्ते दुनिया" for i in range(40)
    ]
    corpus_b = [
        f"omega sigma theta kappa phrase {i} வணக்கம் உலகம்" for i in range(40)
    ]

    dir_a = tmp_path / "tok_a"
    dir_b = tmp_path / "tok_b"
    train_bpe_tokenizer(texts=corpus_a, vocab_size=500, output_dir=dir_a, cfg=cfg)
    train_bpe_tokenizer(texts=corpus_b, vocab_size=500, output_dir=dir_b, cfg=cfg)

    tok_a = SubwordTokenizer(dir_a)
    tok_b = SubwordTokenizer(dir_b)

    assert tok_a.vocab_size == 500
    assert tok_b.vocab_size == 500
    assert tok_a.vocab != tok_b.vocab
    assert tok_a.fingerprint != tok_b.fingerprint

    tok_a.verify_compatibility(tok_a.fingerprint)
    with pytest.raises(ValueError, match="Tokenizer fingerprint mismatch"):
        tok_a.verify_compatibility(tok_b.fingerprint)
    with pytest.raises(ValueError, match="non-empty"):
        tok_a.verify_compatibility("")


def test_subword_tokenizer_rejects_mismatched_tokenizer_json_vocab(tmp_path: Path) -> None:
    """SubwordTokenizer must raise ValueError if tokenizer.json vocab differs from vocab.json."""
    cfg = TokenizerConfig(vocab_sizes=[500], min_frequency=1)
    out_dir = tmp_path / "tok_mismatch"
    train_bpe_tokenizer(
        texts=_build_training_corpus(),
        vocab_size=500,
        output_dir=out_dir,
        cfg=cfg,
    )

    vocab_path = out_dir / "vocab.json"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    # Swap two non-special token IDs in vocab.json while leaving tokenizer.json unchanged
    non_special = [t for t in vocab if t not in {"<pad>", "<bos>", "<eos>", "<unk>"}]
    t1, t2 = non_special[0], non_special[1]
    vocab[t1], vocab[t2] = vocab[t2], vocab[t1]
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError, match="Inconsistent vocabulary"):
        SubwordTokenizer(out_dir)
