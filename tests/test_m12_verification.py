"""Independent M1.2 software verification tests (CPU-only).

Verifies:
1. Cached encoder execution (encode() called once per batch, not per decode step).
2. Batched beam_search_decode equivalence against an unbatched reference decoder.
3. Batched evaluate_condition equivalence (batch_size=1 vs batch_size=4).
4. SubwordTokenizer Unicode & whitespace NFC round-trip with 0 <unk>.
5. Trainer CUDA OOM recovery (B=4 -> B=2 split, logging, B=1 re-raise, gradient equivalence).
"""

from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from src.evaluation.evaluate import evaluate_condition
from src.models.decoding import beam_search_decode
from src.models.transformer import Seq2SeqTransformer, create_causal_mask
from src.tokenization.bpe_tokenizer import SubwordTokenizer, train_bpe_tokenizer
from src.training.batching import collate_mt_batch
from src.training.trainer import Trainer, get_optimization_budget
from src.utils.config import (
    EvaluationConfig,
    ExperimentConfig,
    ModelConfig,
    TokenizerConfig,
    TrainingConfig,
)
from src.utils.repro import set_seed


def _small_model_cfg(max_seq_len: int = 32) -> ModelConfig:
    return ModelConfig(
        d_model=32,
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=64,
        dropout=0.0,
        max_seq_len=max_seq_len,
        tie_embeddings=True,
        tie_output_projection=True,
    )


def _train_test_tokenizer(tmp_path: Path, vocab_size: int = 400) -> SubwordTokenizer:
    corpus = [
        "नमस्ते दुनिया यह एक परीक्षण वाक्य है।",
        "भारत में अनेक भाषाएँ बोली जाती हैं।",
        "शिक्षा और विज्ञान समाज को आगे बढ़ाते हैं।",
        "தமிழ் மொழி மிகவும் பழமையானது மற்றும் இனிமையானது.",
        "கல்வி மனித வாழ்வில் மிக முக்கியமானது.",
        "বাংলা ভাষা ও সংস্কৃতি অনেক সমৃদ্ধ এবং সুন্দর।",
        "বিজ্ঞান ও প্রযুক্তি আমাদের জীবনকে সহজ করেছে।",
        "Machine translation bridges diverse languages across India.",
        "Subword tokenization handles rare words and morphology.",
        "Leading and multiple spaces should round trip cleanly.",
    ]
    tok_cfg = TokenizerConfig(
        vocab_sizes=[vocab_size],
        dropout_p=0.1,
        perturbation_seed=42,
        min_frequency=1,
        shared_vocab=True,
        output_dir=str(tmp_path / "tok_root"),
    )
    tok_dir = train_bpe_tokenizer(
        texts=corpus,
        vocab_size=vocab_size,
        output_dir=tmp_path / "tok",
        cfg=tok_cfg,
    )
    return SubwordTokenizer.from_dir(tok_dir)


# ---------------------------------------------------------------------------
# 1. Cached encoder execution test
# ---------------------------------------------------------------------------


class InstrumentedSeq2SeqTransformer(Seq2SeqTransformer):
    """Seq2SeqTransformer subclass that counts encode() vs decode_step() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.encode_calls: int = 0
        self.decode_step_calls: int = 0

    def reset_counters(self) -> None:
        self.encode_calls = 0
        self.decode_step_calls = 0

    def encode(
        self,
        src: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.encode_calls += 1
        return super().encode(src, src_key_padding_mask=src_key_padding_mask)

    def decode_step(
        self,
        tgt_in: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.decode_step_calls += 1
        return super().decode_step(
            tgt_in=tgt_in,
            memory=memory,
            memory_key_padding_mask=memory_key_padding_mask,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )


def test_cached_encoder_execution_beam_search_and_evaluate(tmp_path: Path) -> None:
    """Assert encode() is called once per batch, not once per decode step."""
    set_seed(42)
    tok = _train_test_tokenizer(tmp_path)
    model = InstrumentedSeq2SeqTransformer(
        src_vocab_size=tok.vocab_size,
        config=_small_model_cfg(max_seq_len=32),
    )
    model.eval()

    # Prevent immediate EOS at step 0 so multiple decode steps execute deterministically.
    with torch.no_grad():
        if not model.config.tie_output_projection:
            model.output_projection.weight[tok.eos_id].fill_(-50.0)

    # Part A: direct beam_search_decode call on a single batch of B=4.
    src = torch.randint(4, tok.vocab_size, (4, 7), dtype=torch.long)
    src_mask = torch.zeros((4, 7), dtype=torch.bool)
    src_mask[0, 5:] = True
    src_mask[2, 4:] = True

    model.reset_counters()
    out = beam_search_decode(
        model=model,
        src=src,
        src_key_padding_mask=src_mask,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        pad_id=tok.pad_id,
        beam_width=3,
        length_penalty=0.6,
        max_len=10,
    )
    assert out.size(0) == 4
    assert model.encode_calls == 1, f"Expected 1 encode call, got {model.encode_calls}"
    assert model.decode_step_calls > 1, (
        f"Expected multiple decode_step calls, got {model.decode_step_calls}"
    )

    # Part B: evaluate_condition across 5 samples with batch_size=2 -> ceil(5/2) = 3 batches.
    test_pairs = [
        ("नमस्ते दुनिया", "Hello world"),
        ("भारत महान है", "India is great"),
        ("தமிழ் மொழி", "Tamil language"),
        ("বাংলা ভাষা", "Bengali language"),
        ("विज्ञान और शिक्षा", "Science and education"),
    ]
    eval_cfg = EvaluationConfig(
        beam_width=3,
        length_penalty=0.6,
        max_decode_len=8,
        batch_size=2,
    )
    model.reset_counters()
    summary, records = evaluate_condition(
        model=model,
        tokenizer=tok,
        test_pairs=test_pairs,
        infer_mode="canonical",
        eval_cfg=eval_cfg,
        device="cpu",
    )
    expected_batches = math.ceil(len(test_pairs) / eval_cfg.batch_size)
    assert len(records) == len(test_pairs)
    assert summary["num_samples"] == len(test_pairs)
    assert model.encode_calls == expected_batches, (
        f"Expected {expected_batches} encode calls (once per batch), got {model.encode_calls}"
    )
    assert model.decode_step_calls > model.encode_calls


# ---------------------------------------------------------------------------
# 2. Beam-search equivalence test (batched vs reference unbatched)
# ---------------------------------------------------------------------------


def _gnmt_length_penalty(length: int, alpha: float) -> float:
    return ((5.0 + float(length)) / 6.0) ** alpha


@torch.inference_mode()
def _reference_unbatched_beam_search(
    model: Seq2SeqTransformer,
    src_1d: torch.Tensor,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    beam_width: int,
    length_penalty: float,
    max_len: int,
) -> list[int]:
    """Independent unbatched per-sentence reference beam-search decoder."""
    effective_max_len = min(max_len, model.config.max_seq_len)
    src_2d = src_1d.unsqueeze(0)
    src_mask = src_2d.eq(pad_id)
    memory = model.encode(src_2d, src_key_padding_mask=src_mask)

    if effective_max_len == 1:
        return [bos_id]

    active: list[tuple[list[int], float]] = [([bos_id], 0.0)]
    completed: list[tuple[list[int], float]] = []

    for _ in range(effective_max_len - 1):
        if not active:
            break

        candidates: list[tuple[list[int], float]] = []
        for prefix, cum_score in active:
            tgt_in = torch.tensor([prefix], dtype=torch.long, device=src_2d.device)
            tgt_mask = create_causal_mask(len(prefix), device=src_2d.device)
            logits = model.decode_step(
                tgt_in=tgt_in,
                memory=memory,
                memory_key_padding_mask=src_mask,
                tgt_mask=tgt_mask,
            )
            log_probs = F.log_softmax(logits[0, -1, :], dim=-1)
            if pad_id != eos_id and 0 <= pad_id < log_probs.size(0):
                log_probs[pad_id] = float("-inf")
            top_k = min(2 * beam_width, log_probs.size(0))
            vals, idxs = torch.topk(log_probs, k=top_k)
            for lp, tok_id in zip(vals.tolist(), idxs.tolist()):
                candidates.append((prefix + [tok_id], cum_score + float(lp)))

        # Sort by raw cumulative log-probability to select top-2K candidates.
        candidates.sort(key=lambda item: item[1], reverse=True)
        top_2k = candidates[: min(2 * beam_width, len(candidates))]

        next_active: list[tuple[list[int], float]] = []
        for seq, raw_score in top_2k:
            if raw_score == float("-inf"):
                continue
            if seq[-1] == eos_id:
                norm_score = raw_score / _gnmt_length_penalty(len(seq), length_penalty)
                completed.append((seq, norm_score))
            else:
                next_active.append((seq, raw_score))
                if len(next_active) == beam_width:
                    break

        active = next_active
        if not active:
            break

        if length_penalty >= 0.0 and len(completed) >= beam_width:
            best_completed = max(s for _, s in completed)
            upper_bound = active[0][1] / _gnmt_length_penalty(
                effective_max_len, length_penalty
            )
            if best_completed >= upper_bound:
                break

    if completed:
        return max(completed, key=lambda item: item[1])[0]

    best_active_seq, _ = max(
        active,
        key=lambda item: item[1] / _gnmt_length_penalty(len(item[0]), length_penalty),
    )
    return best_active_seq


def _extract_hypothesis(seq: list[int], eos_id: int, pad_id: int) -> list[int]:
    """Return tokens up to and including first <eos>, stripping trailing <pad>."""
    out: list[int] = []
    for tok in seq:
        if pad_id != eos_id and tok == pad_id:
            break
        out.append(tok)
        if tok == eos_id:
            break
    return out


def test_beam_search_decode_matches_reference_unbatched() -> None:
    """Assert batched beam_search_decode matches reference unbatched decoder token-for-token."""
    set_seed(123)
    vocab_size = 64
    pad_id, bos_id, eos_id = 0, 1, 2
    model = Seq2SeqTransformer(
        src_vocab_size=vocab_size,
        config=_small_model_cfg(max_seq_len=24),
    )
    model.eval()

    # B=4 with varied true lengths padded to max_src_len=10.
    lengths = [5, 8, 3, 10]
    src = torch.full((4, 10), pad_id, dtype=torch.long)
    for i, length in enumerate(lengths):
        src[i, :length] = torch.randint(4, vocab_size, (length,), dtype=torch.long)
    src_mask = src.eq(pad_id)

    batched_out = beam_search_decode(
        model=model,
        src=src,
        src_key_padding_mask=src_mask,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        beam_width=3,
        length_penalty=0.6,
        max_len=14,
    )
    assert batched_out.size(0) == 4

    for i in range(4):
        ref_seq = _reference_unbatched_beam_search(
            model=model,
            src_1d=src[i],
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
            beam_width=3,
            length_penalty=0.6,
            max_len=14,
        )
        batched_seq = _extract_hypothesis(batched_out[i].tolist(), eos_id=eos_id, pad_id=pad_id)
        assert batched_seq == ref_seq, (
            f"Mismatch for sentence {i}: batched={batched_seq} vs reference={ref_seq}"
        )


# ---------------------------------------------------------------------------
# 3. Batched inference equivalence test (batch_size=1 vs batch_size=4)
# ---------------------------------------------------------------------------


def test_evaluate_condition_batch_size_1_vs_4_equivalence(tmp_path: Path) -> None:
    """Assert evaluate_condition gives identical hypotheses, BLEU, and chrF++ for B=1 vs B=4."""
    set_seed(77)
    tok = _train_test_tokenizer(tmp_path)
    model = Seq2SeqTransformer(
        src_vocab_size=tok.vocab_size,
        config=_small_model_cfg(max_seq_len=48),
    )
    model.eval()

    # Unsorted lengths so length-sorting + order-restoration is actively exercised.
    test_pairs = [
        {"id": "s0", "src": "भारत में अनेक भाषाएँ बोली जाती हैं।", "ref": "Many languages are spoken in India."},
        {"id": "s1", "src": "नमस्ते", "ref": "Hello"},
        {"id": "s2", "src": "தமிழ் மொழி மிகவும் பழமையானது மற்றும் இனிமையானது.", "ref": "Tamil is very ancient and sweet."},
        {"id": "s3", "src": "বাংলা ভাষা", "ref": "Bengali language"},
        {"id": "s4", "src": "शिक्षा और विज्ञान समाज को आगे बढ़ाते हैं।", "ref": "Education and science advance society."},
        {"id": "s5", "src": "ক", "ref": "A"},
        {"id": "s6", "src": "বিজ্ঞান ও প্রযুক্তি আমাদের জীবনকে সহজ করেছে।", "ref": "Science and technology made life easy."},
    ]

    for infer_mode in ("canonical", "perturbed"):
        cfg_b1 = EvaluationConfig(
            beam_width=3,
            length_penalty=0.6,
            max_decode_len=16,
            batch_size=1,
        )
        cfg_b4 = EvaluationConfig(
            beam_width=3,
            length_penalty=0.6,
            max_decode_len=16,
            batch_size=4,
        )

        summary_1, records_1 = evaluate_condition(
            model=model,
            tokenizer=tok,
            test_pairs=test_pairs,
            infer_mode=infer_mode,
            eval_cfg=cfg_b1,
            dropout_p=0.1,
            perturbation_seed=42,
            device="cpu",
        )
        summary_4, records_4 = evaluate_condition(
            model=model,
            tokenizer=tok,
            test_pairs=test_pairs,
            infer_mode=infer_mode,
            eval_cfg=cfg_b4,
            dropout_p=0.1,
            perturbation_seed=42,
            device="cpu",
        )

        assert [r["id"] for r in records_1] == [r["id"] for r in records_4]
        assert [r["hyp"] for r in records_1] == [r["hyp"] for r in records_4]
        assert summary_1["bleu"]["score"] == summary_4["bleu"]["score"]
        assert summary_1["chrfpp"]["score"] == summary_4["chrfpp"]["score"]


# ---------------------------------------------------------------------------
# 4. Unicode & whitespace round-trip test
# ---------------------------------------------------------------------------


def test_subword_tokenizer_unicode_and_whitespace_roundtrip(tmp_path: Path) -> None:
    """Assert 0 <unk> and exact NFC(text) round-trip for NFD Indic, emojis, and spaces."""
    tok = _train_test_tokenizer(tmp_path, vocab_size=400)
    assert tok.byte_fallback is True
    assert tok.prepend_scheme == "never"
    for b in range(256):
        assert f"<0x{b:02X}>" in tok.vocab

    samples = [
        # NFD Devanagari (with nukta + matras)
        unicodedata.normalize("NFD", "नमस्ते दुनिया क़ख़ड़ शिक्षा और विज्ञान"),
        # NFD Tamil (compound vowel signs)
        unicodedata.normalize("NFD", "தமிழ் மொழி கொடுமை கௌதாரி இனிமையானது"),
        # NFD Bengali (nukta + split vowel signs)
        unicodedata.normalize("NFD", "বাংলা ভাষা য় ড় কোমল কৌশল সংস্কৃতি"),
        # Emojis and rare symbols
        "🚀✨🇮🇳 ∑∫∂ ≠ ≈ — © ™ 𐍈",
        # Leading, trailing, and multiple spaces
        "  leading  and   multiple   spaces  ",
        "   नमस्ते   दुनिया   123  ",
    ]

    for text in samples:
        expected_nfc = unicodedata.normalize("NFC", text)

        # Canonical encoding
        canon_ids = tok.encode(text, dropout_p=0.0)
        assert tok.unk_id not in canon_ids, f"Unexpected <unk> in canonical ids for {text!r}"
        canon_decoded = tok.decode(canon_ids, skip_special_tokens=True)
        assert canon_decoded == expected_nfc, (
            f"Canonical round-trip mismatch: {canon_decoded!r} != {expected_nfc!r}"
        )

        # Seeded BPE-dropout (p=0.1) across multiple seeds
        for seed in (42, 123):
            drop_ids = tok.encode(text, dropout_p=0.1, seed=seed)
            assert tok.unk_id not in drop_ids, (
                f"Unexpected <unk> in dropout ids (seed={seed}) for {text!r}"
            )
            drop_decoded = tok.decode(drop_ids, skip_special_tokens=True)
            assert drop_decoded == expected_nfc, (
                f"Dropout round-trip mismatch (seed={seed}): {drop_decoded!r} != {expected_nfc!r}"
            )
            # Determinism check for identical seed
            assert tok.encode(text, dropout_p=0.1, seed=seed) == drop_ids


# ---------------------------------------------------------------------------
# 5. OOM recovery test
# ---------------------------------------------------------------------------


def _make_trainer_cfg(tmp_path: Path, grad_accum_steps: int = 2) -> ExperimentConfig:
    return ExperimentConfig(
        name="oom_verify",
        model=_small_model_cfg(max_seq_len=24),
        training=TrainingConfig(
            seed=42,
            max_steps=4,
            batch_tokens=256,
            max_batch_sentences=8,
            lr=5e-4,
            warmup_steps=2,
            grad_accum_steps=grad_accum_steps,
            mixed_precision="no",
            eval_every_steps=100,
            save_every_steps=100,
            log_every_steps=1,
            num_workers=0,
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
    )


def _make_uniform_batch(batch_size: int, seq_len: int = 6, vocab_size: int = 32) -> dict[str, torch.Tensor]:
    """Create a batch with uniform sequence lengths (no padding) for exact gradient comparison."""
    pairs = []
    for i in range(batch_size):
        src = [4 + ((i + j) % (vocab_size - 4)) for j in range(seq_len)]
        tgt = [1] + [4 + ((i + j + 3) % (vocab_size - 4)) for j in range(seq_len - 1)] + [2]
        pairs.append((src, tgt))
    return collate_mt_batch(pairs, pad_id=0, max_seq_len=24)


def test_trainer_oom_recovery_logs_reraises_and_preserves_gradients(tmp_path: Path) -> None:
    """Verify CUDA OOM splits B=4->B=2, logs oom_recovery, re-raises on B=1, and preserves grads."""
    vocab_size = 32
    cfg_ref = _make_trainer_cfg(tmp_path / "ref", grad_accum_steps=2)
    cfg_oom = _make_trainer_cfg(tmp_path / "oom", grad_accum_steps=2)
    assert get_optimization_budget(cfg_ref) == get_optimization_budget(cfg_oom)

    set_seed(42)
    model_ref = Seq2SeqTransformer(src_vocab_size=vocab_size, config=cfg_ref.model)
    model_oom = Seq2SeqTransformer(src_vocab_size=vocab_size, config=cfg_oom.model)
    model_oom.load_state_dict(model_ref.state_dict())

    dummy_pairs = [([4, 5, 6], [1, 7, 8, 2])]
    trainer_ref = Trainer(
        model=model_ref,
        cfg=cfg_ref,
        train_pairs=dummy_pairs,
        pad_id=0,
        checkpoint_dir=tmp_path / "ref_ckpt",
        device="cpu",
    )
    trainer_oom = Trainer(
        model=model_oom,
        cfg=cfg_oom,
        train_pairs=dummy_pairs,
        pad_id=0,
        checkpoint_dir=tmp_path / "oom_ckpt",
        device="cpu",
    )

    batch_b4 = _make_uniform_batch(batch_size=4, seq_len=6, vocab_size=vocab_size)

    # Reference run without OOM
    trainer_ref.optimizer.zero_grad(set_to_none=True)
    with pytest.MonkeyPatch.context() as mp:
        # Ensure deterministic model mode (dropout=0.0 in config already, but keep train() explicit)
        trainer_ref.model.train()
        ref_loss = trainer_ref._run_microbatch_with_oom_recovery(
            batch_b4,
            grad_accum_steps=cfg_ref.training.grad_accum_steps,
            can_zero_grad=True,
        )
    ref_grads = {
        name: param.grad.detach().clone()
        for name, param in trainer_ref.model.named_parameters()
        if param.grad is not None
    }
    assert len(ref_grads) > 0

    # OOM-injected run: raise torch.cuda.OutOfMemoryError on B >= 4, succeed on B <= 2
    orig_try_microbatch = Trainer._try_microbatch
    attempted_sizes: list[int] = []

    def mock_try_microbatch(
        batch: dict[str, torch.Tensor],
        *,
        grad_accum_steps: int,
        split_divisor: int,
    ) -> float:
        bsz = int(batch["src"].size(0))
        attempted_sizes.append(bsz)
        if bsz >= 4:
            raise torch.cuda.OutOfMemoryError("Mock CUDA OOM on B=4")
        return orig_try_microbatch(
            trainer_oom,
            batch,
            grad_accum_steps=grad_accum_steps,
            split_divisor=split_divisor,
        )

    trainer_oom.optimizer.zero_grad(set_to_none=True)
    trainer_oom.model.train()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trainer_oom, "_try_microbatch", mock_try_microbatch)
        with pytest.warns(RuntimeWarning, match="CUDA OOM on micro-batch size 4"):
            oom_loss = trainer_oom._run_microbatch_with_oom_recovery(
                batch_b4,
                grad_accum_steps=cfg_oom.training.grad_accum_steps,
                can_zero_grad=True,
            )

    assert attempted_sizes == [4, 2, 2]
    assert math.isclose(oom_loss, ref_loss, rel_tol=1e-6, abs_tol=1e-6)

    # Verify gradients match the non-OOM run (optimization budget preserved)
    for name, param in trainer_oom.model.named_parameters():
        if param.grad is not None:
            assert torch.allclose(param.grad, ref_grads[name], atol=1e-5, rtol=1e-5), (
                f"Gradient mismatch for {name} after OOM split recovery"
            )

    # Verify oom_recovery event logged to train_log.jsonl
    assert trainer_oom.log_path.exists()
    with open(trainer_oom.log_path, "r", encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]
    oom_events = [e for e in events if e.get("event") == "oom_recovery"]
    assert len(oom_events) == 1
    assert oom_events[0]["batch_size"] == 4
    assert oom_events[0]["split_sizes"] == [2, 2]
    assert oom_events[0]["split_divisor"] == 2

    # Verify B=1 re-raises torch.cuda.OutOfMemoryError
    batch_b1 = _make_uniform_batch(batch_size=1, seq_len=6, vocab_size=vocab_size)

    def always_oom_b1(
        batch: dict[str, torch.Tensor],
        *,
        grad_accum_steps: int,
        split_divisor: int,
    ) -> float:
        raise torch.cuda.OutOfMemoryError("Mock CUDA OOM on B=1")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trainer_oom, "_try_microbatch", always_oom_b1)
        with pytest.raises(torch.cuda.OutOfMemoryError, match="Mock CUDA OOM on B=1"):
            trainer_oom._run_microbatch_with_oom_recovery(
                batch_b1,
                grad_accum_steps=cfg_oom.training.grad_accum_steps,
                can_zero_grad=True,
            )
