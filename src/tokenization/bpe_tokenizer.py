"""Shared BPE tokenizer training and BPE-dropout inference wrapper.

Trains a shared source+target byte-pair encoding (BPE) vocabulary using
HuggingFace ``tokenizers`` with NFC Unicode normalization and Metaspace
pre-tokenization/decoding, and provides ``SubwordTokenizer`` supporting
both canonical (deterministic) encoding and BPE-dropout (stochastic or
deterministically seeded) encoding with exact NFC round-trip decoding.
"""

from __future__ import annotations

import json
import random
import unicodedata
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from src.utils.config import TokenizerConfig


def _load_merges(merges_path: Path) -> dict[tuple[str, str], int]:
    """Load BPE merge rules from a HuggingFace ``merges.txt`` file."""
    merges: dict[tuple[str, str], int] = {}
    rank = 0
    with open(merges_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line or line.startswith("#version:"):
                continue
            parts = line.split(" ")
            if len(parts) == 2:
                merges[(parts[0], parts[1])] = rank
                rank += 1
    return merges


def _bpe_encode_word(
    word: str,
    merges: dict[tuple[str, str], int],
    dropout_p: float = 0.0,
    rng: random.Random | None = None,
) -> list[str]:
    """Encode a single pre-tokenized word using BPE (optionally with BPE-dropout)."""
    if not word:
        return []
    symbols = list(word)
    if len(symbols) <= 1:
        return symbols

    while len(symbols) > 1:
        best_rank: int | None = None
        best_pair: tuple[str, str] | None = None

        for i in range(len(symbols) - 1):
            pair = (symbols[i], symbols[i + 1])
            rank = merges.get(pair)
            if rank is None:
                continue
            if dropout_p > 0.0 and rng is not None and rng.random() < dropout_p:
                continue
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_pair = pair

        if best_pair is None:
            break

        new_symbols: list[str] = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best_pair:
                new_symbols.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                new_symbols.append(symbols[i])
                i += 1
        symbols = new_symbols

    return symbols


def train_bpe_tokenizer(
    texts: Iterable[str],
    vocab_size: int,
    output_dir: str | Path,
    cfg: TokenizerConfig,
) -> Path:
    """Train a shared source+target BPE tokenizer on NFC-normalized text.

    Saves ``vocab.json``, ``merges.txt``, ``tokenizer.json``, and ``meta.json``
    inside ``output_dir``.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    special_tokens = list(cfg.special_tokens)
    unk_token = "<unk>" if "<unk>" in special_tokens else special_tokens[-1]

    tokenizer = Tokenizer(models.BPE(unk_token=unk_token))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizer.decoder = decoders.Metaspace()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=cfg.min_frequency,
        special_tokens=special_tokens,
    )

    normalized_iter = (unicodedata.normalize("NFC", text) for text in texts)
    tokenizer.train_from_iterator(normalized_iter, trainer=trainer)

    tokenizer.model.save(str(out_path))
    tokenizer.save(str(out_path / "tokenizer.json"))

    meta = {
        "requested_vocab_size": vocab_size,
        "actual_vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": special_tokens,
        "unk_token": unk_token,
        "min_frequency": cfg.min_frequency,
        "dropout_p": cfg.dropout_p,
        "seed": cfg.perturbation_seed,
        "shared_vocab": cfg.shared_vocab,
        "normalization": "NFC",
        "pre_tokenizer": "Metaspace",
    }
    with open(out_path / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return out_path


class SubwordTokenizer:
    """Wrapper around a trained BPE tokenizer supporting canonical and dropout modes."""

    def __init__(self, tokenizer_dir: str | Path) -> None:
        self.tokenizer_dir = Path(tokenizer_dir)
        vocab_path = self.tokenizer_dir / "vocab.json"
        merges_path = self.tokenizer_dir / "merges.txt"
        tokenizer_json_path = self.tokenizer_dir / "tokenizer.json"
        meta_path = self.tokenizer_dir / "meta.json"

        if not vocab_path.exists() or not merges_path.exists():
            raise FileNotFoundError(
                f"Expected vocab.json and merges.txt in {self.tokenizer_dir}"
            )

        with open(vocab_path, "r", encoding="utf-8") as f:
            self.vocab: dict[str, int] = json.load(f)
        self.id_to_token: dict[int, str] = {idx: tok for tok, idx in self.vocab.items()}
        self.merges: dict[tuple[str, str], int] = _load_merges(merges_path)

        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                self.meta: dict = json.load(f)
        else:
            self.meta = {}

        self.special_tokens: list[str] = self.meta.get(
            "special_tokens", ["<pad>", "<bos>", "<eos>", "<unk>"]
        )
        self.unk_token: str = self.meta.get("unk_token", "<unk>")

        if tokenizer_json_path.exists():
            self._canonical_tokenizer = Tokenizer.from_file(str(tokenizer_json_path))
        else:
            bpe_vocab, bpe_merges = models.BPE.read_file(
                str(vocab_path), str(merges_path)
            )
            tok = Tokenizer(
                models.BPE(vocab=bpe_vocab, merges=bpe_merges, unk_token=self.unk_token)
            )
            tok.normalizer = normalizers.NFC()
            tok.pre_tokenizer = pre_tokenizers.Metaspace()
            tok.decoder = decoders.Metaspace()
            self._canonical_tokenizer = tok

        self._hf_vocab, self._hf_merges = models.BPE.read_file(
            str(vocab_path), str(merges_path)
        )
        self._dropout_tokenizers: dict[float, Tokenizer] = {}

        self.pad_id: int = self._resolve_special_id("<pad>", 0)
        self.bos_id: int = self._resolve_special_id("<bos>", 1)
        self.eos_id: int = self._resolve_special_id("<eos>", 2)
        self.unk_id: int = self._resolve_special_id(self.unk_token, 3)

    @classmethod
    def from_dir(cls, tokenizer_dir: str | Path) -> SubwordTokenizer:
        """Load a ``SubwordTokenizer`` from a saved tokenizer directory."""
        return cls(tokenizer_dir)

    def _resolve_special_id(self, token: str, fallback: int) -> int:
        tok_id = self._canonical_tokenizer.token_to_id(token)
        if tok_id is not None:
            return tok_id
        return self.vocab.get(token, fallback)

    @property
    def vocab_size(self) -> int:
        """Total vocabulary size including special tokens."""
        return self._canonical_tokenizer.get_vocab_size()

    def _get_hf_dropout_tokenizer(self, dropout_p: float) -> Tokenizer:
        if dropout_p not in self._dropout_tokenizers:
            tok = Tokenizer(
                models.BPE(
                    vocab=self._hf_vocab,
                    merges=self._hf_merges,
                    dropout=dropout_p,
                    unk_token=self.unk_token,
                )
            )
            tok.normalizer = normalizers.NFC()
            tok.pre_tokenizer = pre_tokenizers.Metaspace()
            tok.decoder = decoders.Metaspace()
            self._dropout_tokenizers[dropout_p] = tok
        return self._dropout_tokenizers[dropout_p]

    @staticmethod
    def _validate_dropout(dropout_p: float) -> None:
        if not (0.0 <= dropout_p <= 1.0):
            raise ValueError(f"dropout_p must be in [0.0, 1.0], got {dropout_p}")

    def _encode_pieces_seeded(
        self, text: str, dropout_p: float, seed: int
    ) -> list[str]:
        normalized = unicodedata.normalize("NFC", text)
        if not normalized:
            return []
        pre_tokenized = self._canonical_tokenizer.pre_tokenizer.pre_tokenize_str(
            normalized
        )
        rng = random.Random(seed)
        pieces: list[str] = []
        for word, _ in pre_tokenized:
            pieces.extend(
                _bpe_encode_word(
                    word=word,
                    merges=self.merges,
                    dropout_p=dropout_p,
                    rng=rng,
                )
            )
        return pieces

    def encode_pieces(
        self,
        text: str,
        dropout_p: float = 0.0,
        seed: int | None = None,
    ) -> list[str]:
        """Encode text into subword piece strings."""
        self._validate_dropout(dropout_p)
        if dropout_p == 0.0:
            return self._canonical_tokenizer.encode(text).tokens
        if seed is not None:
            return self._encode_pieces_seeded(text, dropout_p=dropout_p, seed=seed)
        if dropout_p < 1.0:
            return self._get_hf_dropout_tokenizer(dropout_p).encode(text).tokens
        return self._encode_pieces_seeded(
            text, dropout_p=dropout_p, seed=random.randrange(0, 2**31)
        )

    def encode(
        self,
        text: str,
        dropout_p: float = 0.0,
        seed: int | None = None,
    ) -> list[int]:
        """Encode text into subword token IDs."""
        self._validate_dropout(dropout_p)
        if dropout_p == 0.0:
            return self._canonical_tokenizer.encode(text).ids
        if seed is not None:
            pieces = self._encode_pieces_seeded(text, dropout_p=dropout_p, seed=seed)
            return [self.vocab.get(piece, self.unk_id) for piece in pieces]
        if dropout_p < 1.0:
            return self._get_hf_dropout_tokenizer(dropout_p).encode(text).ids
        pieces = self._encode_pieces_seeded(
            text, dropout_p=dropout_p, seed=random.randrange(0, 2**31)
        )
        return [self.vocab.get(piece, self.unk_id) for piece in pieces]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode subword token IDs back into a string."""
        return self._canonical_tokenizer.decode(
            ids, skip_special_tokens=skip_special_tokens
        )
