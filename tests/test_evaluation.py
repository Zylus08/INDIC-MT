"""Unit tests for INDIC-MT evaluation metrics and evaluation pipeline."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.evaluation.evaluate import evaluate_condition
from src.evaluation.metrics import (
    compute_corpus_bleu,
    compute_corpus_chrfpp,
    compute_sentence_diagnostics,
    compute_text_fertility,
)
from src.utils.config import EvaluationConfig


class _MockCharTokenizer:
    """Deterministic character-level tokenizer with canonical and perturbed modes."""

    def __init__(self, texts: list[str]) -> None:
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.unk_id = 3
        self._tok_to_id: dict[str, int] = {
            "<pad>": 0,
            "<bos>": 1,
            "<eos>": 2,
            "<unk>": 3,
        }
        self._id_to_tok: dict[int, str] = {v: k for k, v in self._tok_to_id.items()}

        chars = sorted({ch for t in texts for ch in unicodedata.normalize("NFC", t)})
        for ch in chars:
            idx = len(self._tok_to_id)
            self._tok_to_id[ch] = idx
            self._id_to_tok[idx] = ch

        # Multi-char merge token for canonical vs perturbed distinction
        self.vocab_size = len(self._tok_to_id)
        self.last_perturbed_calls: list[tuple[str, float, int]] = []

    def token_to_id(self, token: str) -> int | None:
        return self._tok_to_id.get(token)

    def encode_canonical(self, text: str) -> list[int]:
        text_nfc = unicodedata.normalize("NFC", text)
        return [self._tok_to_id.get(ch, self.unk_id) for ch in text_nfc]

    def encode_perturbed(self, text: str, dropout_p: float = 0.1, seed: int = 42) -> list[int]:
        self.last_perturbed_calls.append((text, dropout_p, seed))
        return self.encode_canonical(text)

    def encode(self, text: str) -> list[int]:
        return self.encode_canonical(text)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        special = {self.pad_id, self.bos_id, self.eos_id}
        chars = []
        for idx in ids:
            if skip_special_tokens and idx in special:
                continue
            chars.append(self._id_to_tok.get(idx, "<unk>"))
        return "".join(chars)


class _BrokenRoundTripTokenizer(_MockCharTokenizer):
    """Tokenizer that drops characters on decode to trigger NFC round-trip failure."""

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "corrupted"


class _MockEchoSeq2Seq(nn.Module):
    """Deterministic seq2seq model that outputs the exact target for each source."""

    def __init__(self, vocab_size: int, eos_id: int, src_to_tgt: dict[tuple[int, ...], list[int]]) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.eos_id = eos_id
        self.src_to_tgt = src_to_tgt
        self.dummy = nn.Parameter(torch.zeros(1))

    def encode(self, src_ids: torch.Tensor) -> torch.Tensor:
        # Store source sequence in memory tensor of shape (B, S, 1)
        return src_ids.unsqueeze(-1).float()

    def decode(self, tgt_ids: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        batch_size, tgt_len = tgt_ids.shape
        logits = torch.full(
            (batch_size, tgt_len, self.vocab_size), -100.0, device=tgt_ids.device
        )
        src_seq = tuple(int(x) for x in memory[0, :, 0].tolist())
        expected_tgt = self.src_to_tgt[src_seq] + [self.eos_id]

        # tgt_ids starts with <bos>, so step t predicts expected_tgt[t]
        step = tgt_len - 1
        next_tok = expected_tgt[step] if step < len(expected_tgt) else self.eos_id
        logits[:, -1, next_tok] = 0.0
        return logits


def test_identical_predictions_give_perfect_bleu_and_chrfpp() -> None:
    refs = [
        "The quick brown fox jumps over the lazy dog.",
        "नमस्ते दुनिया, यह एक परीक्षण है।",
    ]
    hyps = list(refs)

    bleu = compute_corpus_bleu(hyps, refs)
    chrf = compute_corpus_chrfpp(hyps, refs)
    diags = compute_sentence_diagnostics(hyps, refs)

    assert bleu["score"] == pytest.approx(100.0, abs=1e-6)
    assert bleu["bp"] == pytest.approx(1.0, abs=1e-6)
    assert len(bleu["precisions"]) == 4
    assert isinstance(bleu["signature"], str) and "version:" in bleu["signature"]

    assert chrf["score"] == pytest.approx(100.0, abs=1e-6)
    assert isinstance(chrf["signature"], str) and "nw:2" in chrf["signature"]

    assert len(diags) == 2
    for d in diags:
        assert d["sentence_bleu"] == pytest.approx(100.0, abs=1e-6)
        assert d["sentence_chrfpp"] == pytest.approx(100.0, abs=1e-6)


def test_text_fertility_matches_manual_counts() -> None:
    texts = ["one two three", "four five"]  # 3 + 2 = 5 whitespace words
    token_counts = [6, 4]  # 10 total subword tokens -> fertility = 2.0
    assert compute_text_fertility(token_counts, texts) == pytest.approx(2.0, abs=1e-9)

    assert compute_text_fertility([0], ["   "]) == 0.0

    with pytest.raises(ValueError):
        compute_text_fertility([1, 2], ["only one"])


def test_evaluate_condition_exports_jsonl_and_metrics(tmp_path: Path) -> None:
    # Include NFD-decomposed Hindi text to verify NFC normalization + round-trip
    src_nfd = unicodedata.normalize("NFD", "नमस्ते भारत")
    ref_1 = "Hello India"
    src_2 = "आज मौसम अच्छा है"
    ref_2 = "The weather is good today"

    test_pairs = [
        {"id": "sample_0", "src": src_nfd, "ref": ref_1},
        {"id": "sample_1", "src": src_2, "ref": ref_2},
    ]

    tokenizer = _MockCharTokenizer([src_nfd, ref_1, src_2, ref_2])
    src_to_tgt = {
        tuple(tokenizer.encode_canonical(src_nfd)): tokenizer.encode_canonical(ref_1),
        tuple(tokenizer.encode_canonical(src_2)): tokenizer.encode_canonical(ref_2),
    }
    model = _MockEchoSeq2Seq(tokenizer.vocab_size, tokenizer.eos_id, src_to_tgt)

    eval_cfg = EvaluationConfig(
        beam_width=2,
        length_penalty=0.6,
        max_decode_len=64,
        predictions_dir=str(tmp_path / "preds"),
        metrics_dir=str(tmp_path / "metrics"),
    )

    summary, records = evaluate_condition(
        model=model,
        tokenizer=tokenizer,
        test_pairs=test_pairs,
        infer_mode="canonical",
        eval_cfg=eval_cfg,
        eval_id="test_condA",
    )

    assert summary["bleu"]["score"] == pytest.approx(100.0, abs=1e-6)
    assert summary["chrfpp"]["score"] == pytest.approx(100.0, abs=1e-6)
    assert "bleu" in summary["signatures"] and "chrfpp" in summary["signatures"]
    assert summary["nfc_roundtrip_verified"] is True
    assert summary["src_fertility"] == pytest.approx(
        sum(r["src_tokens"] for r in records)
        / sum(len(r["src"].split()) for r in records),
        abs=1e-9,
    )

    pred_file = tmp_path / "preds" / "test_condA.jsonl"
    met_file = tmp_path / "metrics" / "test_condA.json"
    assert pred_file.exists()
    assert met_file.exists()

    lines = pred_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    expected_keys = {
        "id",
        "src",
        "ref",
        "hyp",
        "src_tokens",
        "sentence_bleu",
        "sentence_chrfpp",
    }
    for line in lines:
        obj = json.loads(line)
        assert set(obj.keys()) == expected_keys
        assert obj["src"] == unicodedata.normalize("NFC", obj["src"])
        assert obj["hyp"] == obj["ref"]

    loaded_summary = json.loads(met_file.read_text(encoding="utf-8"))
    assert loaded_summary["signatures"]["bleu"] == summary["bleu"]["signature"]
    assert loaded_summary["signatures"]["chrfpp"] == summary["chrfpp"]["signature"]


def test_evaluate_condition_perturbed_mode_and_nfc_failure(tmp_path: Path) -> None:
    pairs = [("अ आ", "a b")]
    tokenizer = _MockCharTokenizer(["अ आ", "a b"])
    src_to_tgt = {
        tuple(tokenizer.encode_canonical("अ आ")): tokenizer.encode_canonical("a b"),
    }
    model = _MockEchoSeq2Seq(tokenizer.vocab_size, tokenizer.eos_id, src_to_tgt)
    eval_cfg = EvaluationConfig(beam_width=1, max_decode_len=16)

    summary, _ = evaluate_condition(
        model=model,
        tokenizer=tokenizer,
        test_pairs=pairs,
        infer_mode="perturbed",
        eval_cfg=eval_cfg,
        dropout_p=0.15,
        perturbation_seed=99,
    )
    assert summary["dropout_p"] == pytest.approx(0.15)
    assert tokenizer.last_perturbed_calls == [("अ आ", 0.15, 99)]

    broken_tok = _BrokenRoundTripTokenizer(["अ आ", "a b"])
    with pytest.raises(ValueError, match="NFC round-trip failed"):
        evaluate_condition(
            model=model,
            tokenizer=broken_tok,
            test_pairs=pairs,
            infer_mode="canonical",
            eval_cfg=eval_cfg,
        )
