"""Shared BPE tokenizer training and BPE-dropout inference wrapper.

Trains a shared source+target byte-pair encoding (BPE) vocabulary using
HuggingFace ``tokenizers`` with NFC Unicode normalization and Metaspace
pre-tokenization/decoding, and provides ``SubwordTokenizer`` supporting
both canonical (deterministic) encoding and BPE-dropout (stochastic or
deterministically seeded) encoding with exact NFC round-trip decoding.
"""

from __future__ import annotations

import hashlib
import json
import random
import unicodedata
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from src.utils.config import TokenizerConfig


_BYTE_TOKENS: list[str] = [f"<0x{b:02X}>" for b in range(256)]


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
    vocab: dict[str, int] | None = None,
    byte_fallback: bool = False,
) -> list[str]:
    """Encode a single pre-tokenized word using BPE (optionally with BPE-dropout)."""
    if not word:
        return []
    if byte_fallback and vocab is not None:
        symbols: list[str] = []
        for ch in word:
            if ch in vocab:
                symbols.append(ch)
            else:
                symbols.extend(f"<0x{b:02X}>" for b in ch.encode("utf-8"))
    else:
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


def _build_decoder(byte_fallback: bool, prepend_scheme: str) -> decoders.Decoder:
    """Build the HF decoder matching the tokenizer's Metaspace and byte-fallback settings."""
    metaspace_dec = decoders.Metaspace(prepend_scheme=prepend_scheme)
    if byte_fallback:
        return decoders.Sequence([decoders.ByteFallback(), metaspace_dec])
    return metaspace_dec


def compute_tokenizer_fingerprint(tokenizer_dir: str | Path) -> str:
    """Compute a deterministic SHA-256 hex digest for a saved tokenizer directory.

    Hashes a canonical JSON representation of:
    - ``vocab.json`` (exact token -> ID mapping)
    - ``merges.txt`` (exact merge lines)
    - normalized ``meta.json`` fields (``special_tokens``, ``unk_token``,
      ``byte_fallback``, ``prepend_scheme``, ``normalization``, ``actual_vocab_size``)

    Mutable metadata fields such as ``fingerprint`` and ``created_at`` are
    excluded so that frozen tokenizers produce identical fingerprints before
    and after recording ``fingerprint`` in ``meta.json``.
    """
    tok_dir = Path(tokenizer_dir)
    vocab_path = tok_dir / "vocab.json"
    merges_path = tok_dir / "merges.txt"
    meta_path = tok_dir / "meta.json"

    if not vocab_path.exists() or not merges_path.exists():
        raise FileNotFoundError(
            f"Expected vocab.json and merges.txt in {tok_dir}"
        )

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab: dict[str, int] = json.load(f)
    with open(merges_path, "r", encoding="utf-8") as f:
        merges_lines: list[str] = f.read().splitlines()

    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            raw_meta: dict = json.load(f)
    else:
        raw_meta = {}

    byte_fallback = raw_meta.get("byte_fallback", "<0x00>" in vocab)
    normalized_meta = {
        "special_tokens": raw_meta.get(
            "special_tokens", ["<pad>", "<bos>", "<eos>", "<unk>"]
        ),
        "unk_token": raw_meta.get("unk_token", "<unk>"),
        "byte_fallback": byte_fallback,
        "prepend_scheme": raw_meta.get(
            "prepend_scheme", "never" if byte_fallback else "always"
        ),
        "normalization": raw_meta.get("normalization", "NFC"),
        "actual_vocab_size": raw_meta.get("actual_vocab_size", len(vocab)),
    }

    payload = {
        "vocab": vocab,
        "merges": merges_lines,
        "meta": normalized_meta,
    }
    canonical_json = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def train_bpe_tokenizer(
    texts: Iterable[str],
    vocab_size: int,
    output_dir: str | Path,
    cfg: TokenizerConfig,
) -> Path:
    """Train a shared source+target BPE tokenizer on NFC-normalized text.

    Enables UTF-8 byte fallback (``<0x00>``..``<0xFF>``) and
    ``Metaspace(prepend_scheme="never")`` so arbitrary Unicode text and
    leading whitespace round-trip to NFC without ``<unk>`` tokens.

    Saves ``vocab.json``, ``merges.txt``, ``tokenizer.json``, and ``meta.json``
    inside ``output_dir``.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    special_tokens = list(cfg.special_tokens)
    unk_token = "<unk>" if "<unk>" in special_tokens else special_tokens[-1]
    prepend_scheme = "never"

    tokenizer = Tokenizer(models.BPE(unk_token=unk_token, byte_fallback=True))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme=prepend_scheme)
    tokenizer.decoder = _build_decoder(byte_fallback=True, prepend_scheme=prepend_scheme)

    # Reserve 256 slots for UTF-8 byte fallback tokens so final vocab_size <= requested vocab_size.
    trainer_vocab_size = max(vocab_size - len(_BYTE_TOKENS), len(special_tokens))
    trainer = trainers.BpeTrainer(
        vocab_size=trainer_vocab_size,
        min_frequency=cfg.min_frequency,
        special_tokens=special_tokens,
    )

    normalized_iter = (unicodedata.normalize("NFC", text) for text in texts)
    tokenizer.train_from_iterator(normalized_iter, trainer=trainer)

    tokenizer.model.save(str(out_path))
    vocab_path = out_path / "vocab.json"
    merges_path = out_path / "merges.txt"

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab: dict[str, int] = json.load(f)
    for byte_tok in _BYTE_TOKENS:
        if byte_tok not in vocab:
            vocab[byte_tok] = len(vocab)
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)

    bpe_vocab, bpe_merges = models.BPE.read_file(str(vocab_path), str(merges_path))
    final_tokenizer = Tokenizer(
        models.BPE(
            vocab=bpe_vocab,
            merges=bpe_merges,
            unk_token=unk_token,
            byte_fallback=True,
        )
    )
    final_tokenizer.normalizer = normalizers.NFC()
    final_tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(
        prepend_scheme=prepend_scheme
    )
    final_tokenizer.decoder = _build_decoder(
        byte_fallback=True, prepend_scheme=prepend_scheme
    )
    final_tokenizer.add_special_tokens(special_tokens)
    final_tokenizer.save(str(out_path / "tokenizer.json"))

    meta = {
        "requested_vocab_size": vocab_size,
        "actual_vocab_size": final_tokenizer.get_vocab_size(),
        "special_tokens": special_tokens,
        "unk_token": unk_token,
        "min_frequency": cfg.min_frequency,
        "dropout_p": cfg.dropout_p,
        "seed": cfg.perturbation_seed,
        "shared_vocab": cfg.shared_vocab,
        "normalization": "NFC",
        "pre_tokenizer": "Metaspace",
        "prepend_scheme": prepend_scheme,
        "byte_fallback": True,
    }
    meta_path = out_path / "meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    meta["fingerprint"] = compute_tokenizer_fingerprint(out_path)
    with open(meta_path, "w", encoding="utf-8") as f:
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
        self.byte_fallback: bool = self.meta.get(
            "byte_fallback", "<0x00>" in self.vocab
        )
        self.prepend_scheme: str = self.meta.get(
            "prepend_scheme", "never" if self.byte_fallback else "always"
        )

        if tokenizer_json_path.exists():
            self._canonical_tokenizer = Tokenizer.from_file(str(tokenizer_json_path))
            canonical_vocab = self._canonical_tokenizer.get_vocab()
            if canonical_vocab != self.vocab:
                raise ValueError(
                    f"Inconsistent vocabulary between tokenizer.json and vocab.json in "
                    f"{self.tokenizer_dir}: tokenizer.json has {len(canonical_vocab)} entries, "
                    f"vocab.json has {len(self.vocab)} entries."
                )
        else:
            bpe_vocab, bpe_merges = models.BPE.read_file(
                str(vocab_path), str(merges_path)
            )
            tok = Tokenizer(
                models.BPE(
                    vocab=bpe_vocab,
                    merges=bpe_merges,
                    unk_token=self.unk_token,
                    byte_fallback=self.byte_fallback,
                )
            )
            tok.normalizer = normalizers.NFC()
            tok.pre_tokenizer = pre_tokenizers.Metaspace(
                prepend_scheme=self.prepend_scheme
            )
            tok.decoder = _build_decoder(
                byte_fallback=self.byte_fallback, prepend_scheme=self.prepend_scheme
            )
            tok.add_special_tokens(self.special_tokens)
            self._canonical_tokenizer = tok

        self._hf_vocab, self._hf_merges = models.BPE.read_file(
            str(vocab_path), str(merges_path)
        )
        self._dropout_tokenizers: dict[float, Tokenizer] = {}

        self.pad_id: int = self._resolve_special_id("<pad>", 0)
        self.bos_id: int = self._resolve_special_id("<bos>", 1)
        self.eos_id: int = self._resolve_special_id("<eos>", 2)
        self.unk_id: int = self._resolve_special_id(self.unk_token, 3)
        self._fingerprint: str = compute_tokenizer_fingerprint(self.tokenizer_dir)

    @property
    def fingerprint(self) -> str:
        """Deterministic SHA-256 hex digest identifying this tokenizer's artifacts."""
        return self._fingerprint

    def verify_compatibility(self, expected_fingerprint: str) -> None:
        """Verify that this tokenizer matches ``expected_fingerprint``.

        Raises ``ValueError`` if ``expected_fingerprint`` is empty or does not match.
        """
        if not expected_fingerprint:
            raise ValueError(
                "expected_fingerprint must be a non-empty SHA-256 hex digest."
            )
        if self._fingerprint != expected_fingerprint:
            raise ValueError(
                f"Tokenizer fingerprint mismatch for {self.tokenizer_dir}: "
                f"expected {expected_fingerprint}, got {self._fingerprint}."
            )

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
                    byte_fallback=self.byte_fallback,
                )
            )
            tok.normalizer = normalizers.NFC()
            tok.pre_tokenizer = pre_tokenizers.Metaspace(
                prepend_scheme=self.prepend_scheme
            )
            tok.decoder = _build_decoder(
                byte_fallback=self.byte_fallback, prepend_scheme=self.prepend_scheme
            )
            tok.add_special_tokens(self.special_tokens)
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
                    vocab=self.vocab,
                    byte_fallback=self.byte_fallback,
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
