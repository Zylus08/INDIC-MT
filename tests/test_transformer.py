"""Unit tests for Seq2SeqTransformer and autoregressive decoding."""

from __future__ import annotations

import pytest
import torch

from src.models.decoding import beam_search_decode, greedy_decode
from src.models.transformer import (
    PositionalEncoding,
    Seq2SeqTransformer,
    create_causal_mask,
    create_padding_mask,
)
from src.utils.config import ModelConfig

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
VOCAB_SIZE = 32


def _make_small_config(
    tie_embeddings: bool = True,
    tie_output_projection: bool = True,
    max_seq_len: int = 32,
) -> ModelConfig:
    return ModelConfig(
        d_model=32,
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=64,
        dropout=0.1,
        max_seq_len=max_seq_len,
        tie_embeddings=tie_embeddings,
        tie_output_projection=tie_output_projection,
    )


def test_masks_and_positional_encoding_shapes() -> None:
    seq = torch.tensor([[1, 5, 6, PAD_ID, PAD_ID], [2, 3, PAD_ID, PAD_ID, PAD_ID]])
    pad_mask = create_padding_mask(seq, PAD_ID)
    assert pad_mask.dtype == torch.bool
    assert pad_mask.shape == (2, 5)
    assert torch.equal(
        pad_mask,
        torch.tensor(
            [[False, False, False, True, True], [False, False, True, True, True]]
        ),
    )

    causal_mask = create_causal_mask(4)
    assert causal_mask.dtype == torch.bool
    assert causal_mask.shape == (4, 4)
    assert torch.equal(
        causal_mask,
        torch.tensor(
            [
                [False, True, True, True],
                [False, False, True, True],
                [False, False, False, True],
                [False, False, False, False],
            ]
        ),
    )

    pe = PositionalEncoding(d_model=32, dropout=0.0, max_len=16)
    x = torch.zeros(2, 10, 32)
    out = pe(x)
    assert out.shape == (2, 10, 32)

    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        pe(torch.zeros(1, 17, 32))


def test_transformer_tensor_dimensions_and_loss() -> None:
    torch.manual_seed(42)
    cfg = _make_small_config()
    model = Seq2SeqTransformer(VOCAB_SIZE, VOCAB_SIZE, cfg)
    model.eval()

    src = torch.randint(3, VOCAB_SIZE, (3, 7))
    tgt_in = torch.randint(3, VOCAB_SIZE, (3, 5))
    tgt_out = torch.randint(3, VOCAB_SIZE, (3, 5))
    tgt_out[:, -1] = PAD_ID

    src_pad_mask = create_padding_mask(src, PAD_ID)
    tgt_pad_mask = create_padding_mask(tgt_in, PAD_ID)

    memory = model.encode(src, src_key_padding_mask=src_pad_mask)
    assert memory.shape == (3, 7, cfg.d_model)

    step_logits = model.decode_step(
        tgt_in,
        memory,
        memory_key_padding_mask=src_pad_mask,
        tgt_mask=create_causal_mask(tgt_in.size(1)),
    )
    assert step_logits.shape == (3, 5, VOCAB_SIZE)

    logits = model(
        src,
        tgt_in,
        src_key_padding_mask=src_pad_mask,
        tgt_key_padding_mask=tgt_pad_mask,
    )
    assert logits.shape == (3, 5, VOCAB_SIZE)
    assert torch.allclose(logits, step_logits, atol=1e-5)

    loss = model.compute_loss(logits, tgt_out, pad_id=PAD_ID, label_smoothing=0.1)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() > 0.0


def test_padding_mask_invariance() -> None:
    torch.manual_seed(7)
    cfg = _make_small_config()
    model = Seq2SeqTransformer(VOCAB_SIZE, VOCAB_SIZE, cfg)
    model.eval()

    src_a = torch.tensor(
        [
            [4, 5, 6, PAD_ID, PAD_ID],
            [7, 8, 9, 10, PAD_ID],
        ]
    )
    # Replace masked pad positions with arbitrary non-pad IDs while keeping mask identical.
    src_b = torch.tensor(
        [
            [4, 5, 6, 19, 25],
            [7, 8, 9, 10, 30],
        ]
    )
    src_pad_mask = create_padding_mask(src_a, PAD_ID)
    tgt_in = torch.tensor([[BOS_ID, 11, 12], [BOS_ID, 13, 14]])

    with torch.no_grad():
        mem_a = model.encode(src_a, src_key_padding_mask=src_pad_mask)
        mem_b = model.encode(src_b, src_key_padding_mask=src_pad_mask)
        assert torch.allclose(mem_a[0, :3], mem_b[0, :3], atol=1e-5)
        assert torch.allclose(mem_a[1, :4], mem_b[1, :4], atol=1e-5)

        logits_a = model(src_a, tgt_in, src_key_padding_mask=src_pad_mask)
        logits_b = model(src_b, tgt_in, src_key_padding_mask=src_pad_mask)
        assert torch.allclose(logits_a, logits_b, atol=1e-5)


def test_causal_mask_invariance() -> None:
    torch.manual_seed(11)
    cfg = _make_small_config()
    model = Seq2SeqTransformer(VOCAB_SIZE, VOCAB_SIZE, cfg)
    model.eval()

    src = torch.tensor([[4, 5, 6, 7], [8, 9, 10, 11]])
    tgt_a = torch.tensor([[BOS_ID, 5, 6, 7, 8], [BOS_ID, 9, 10, 11, 12]])
    # Modify future tokens at positions >= 2.
    tgt_b = torch.tensor([[BOS_ID, 5, 20, 21, 22], [BOS_ID, 9, 23, 24, 25]])

    with torch.no_grad():
        logits_a = model(src, tgt_a)
        logits_b = model(src, tgt_b)

    # Positions 0 and 1 must be invariant to changes at positions >= 2.
    assert torch.allclose(logits_a[:, :2, :], logits_b[:, :2, :], atol=1e-5)
    # Position 2+ should differ because input at position 2 changed.
    assert not torch.allclose(logits_a[:, 2:, :], logits_b[:, 2:, :], atol=1e-5)


def test_weight_tying_and_gradient_propagation() -> None:
    torch.manual_seed(19)
    tied_model = Seq2SeqTransformer(
        VOCAB_SIZE,
        VOCAB_SIZE,
        _make_small_config(tie_embeddings=True, tie_output_projection=True),
    )
    assert tied_model.src_embedding.weight is tied_model.tgt_embedding.weight
    assert tied_model.output_projection.weight is tied_model.tgt_embedding.weight

    untied_model = Seq2SeqTransformer(
        VOCAB_SIZE,
        VOCAB_SIZE + 4,
        _make_small_config(tie_embeddings=False, tie_output_projection=False),
    )
    assert untied_model.src_embedding.weight is not untied_model.tgt_embedding.weight
    assert untied_model.output_projection.weight is not untied_model.tgt_embedding.weight

    with pytest.raises(ValueError, match="tie_embeddings=True"):
        Seq2SeqTransformer(
            VOCAB_SIZE,
            VOCAB_SIZE + 1,
            _make_small_config(tie_embeddings=True),
        )

    tied_model.train()
    src = torch.randint(3, VOCAB_SIZE, (2, 6))
    tgt_in = torch.tensor([[BOS_ID, 4, 5, 6], [BOS_ID, 7, 8, PAD_ID]])
    tgt_out = torch.tensor([[4, 5, 6, EOS_ID], [7, 8, EOS_ID, PAD_ID]])

    logits = tied_model(
        src,
        tgt_in,
        src_key_padding_mask=create_padding_mask(src, PAD_ID),
        tgt_key_padding_mask=create_padding_mask(tgt_in, PAD_ID),
    )
    loss = tied_model.compute_loss(logits, tgt_out, pad_id=PAD_ID)
    loss.backward()

    for name, param in tied_model.named_parameters():
        assert param.requires_grad
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"


def test_greedy_decode_behavior() -> None:
    torch.manual_seed(23)
    cfg = _make_small_config(max_seq_len=20)
    model = Seq2SeqTransformer(VOCAB_SIZE, VOCAB_SIZE, cfg)
    model.eval()

    src = torch.tensor([[4, 5, 6, PAD_ID], [7, 8, 9, 10]])
    src_mask = create_padding_mask(src, PAD_ID)

    out1 = greedy_decode(
        model, src, src_mask, bos_id=BOS_ID, eos_id=EOS_ID, pad_id=PAD_ID, max_len=12
    )
    out2 = greedy_decode(
        model, src, src_mask, bos_id=BOS_ID, eos_id=EOS_ID, pad_id=PAD_ID, max_len=12
    )
    assert out1.shape[0] == 2
    assert 1 <= out1.shape[1] <= 12
    assert torch.all(out1[:, 0] == BOS_ID)
    assert torch.equal(out1, out2)

    # Verify early EOS stops sequence and pads remainder if another batch item continues.
    class _FixedStepModel(Seq2SeqTransformer):
        def decode_step(
            self,
            tgt_in: torch.Tensor,
            memory: torch.Tensor,
            memory_key_padding_mask: torch.Tensor | None = None,
            tgt_mask: torch.Tensor | None = None,
            tgt_key_padding_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            b, t = tgt_in.shape
            logits = torch.full((b, t, self.tgt_vocab_size), -10.0)
            # Item 0 emits EOS on step 1 (t == 1); item 1 emits token 5 then EOS on step 2.
            if t == 1:
                logits[0, -1, EOS_ID] = 10.0
                logits[1, -1, 5] = 10.0
            else:
                logits[0, -1, 9] = 10.0
                logits[1, -1, EOS_ID] = 10.0
            return logits

    fixed_model = _FixedStepModel(VOCAB_SIZE, VOCAB_SIZE, cfg)
    out_fixed = greedy_decode(
        fixed_model,
        src,
        src_mask,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        pad_id=PAD_ID,
        max_len=10,
    )
    assert torch.equal(
        out_fixed,
        torch.tensor(
            [
                [BOS_ID, EOS_ID, PAD_ID],
                [BOS_ID, 5, EOS_ID],
            ]
        ),
    )


def test_beam_search_decode_and_scoring() -> None:
    torch.manual_seed(29)
    cfg = _make_small_config(max_seq_len=20)
    model = Seq2SeqTransformer(VOCAB_SIZE, VOCAB_SIZE, cfg)
    model.eval()

    src = torch.tensor([[4, 5, 6, PAD_ID], [7, 8, 9, 10]])
    src_mask = create_padding_mask(src, PAD_ID)

    beam_out = beam_search_decode(
        model,
        src,
        src_mask,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        pad_id=PAD_ID,
        beam_width=4,
        length_penalty=0.6,
        max_len=10,
    )
    assert beam_out.shape[0] == 2
    assert 1 <= beam_out.shape[1] <= 10
    assert torch.all(beam_out[:, 0] == BOS_ID)

    # Synthetic deterministic model where greedy picks a locally high-prob dead end,
    # while beam search finds the globally higher-probability path.
    class _PathModel(Seq2SeqTransformer):
        def decode_step(
            self,
            tgt_in: torch.Tensor,
            memory: torch.Tensor,
            memory_key_padding_mask: torch.Tensor | None = None,
            tgt_mask: torch.Tensor | None = None,
            tgt_key_padding_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            b, t = tgt_in.shape
            logits = torch.full((b, t, self.tgt_vocab_size), -20.0)
            for idx in range(b):
                prefix = tgt_in[idx].tolist()
                if prefix == [BOS_ID]:
                    # Token 4 has slightly higher prob than token 5.
                    logits[idx, -1, 4] = 2.0
                    logits[idx, -1, 5] = 1.5
                elif prefix == [BOS_ID, 4]:
                    # Dead end: splits probability across tokens 6..11, low EOS prob.
                    logits[idx, -1, 6:12] = 0.0
                    logits[idx, -1, EOS_ID] = -5.0
                elif prefix[:2] == [BOS_ID, 4]:
                    # Continues splitting probability across tokens 6..11.
                    logits[idx, -1, 6:12] = 0.0
                    logits[idx, -1, EOS_ID] = -5.0
                elif prefix == [BOS_ID, 5]:
                    # High probability to EOS!
                    logits[idx, -1, EOS_ID] = 5.0
                else:
                    logits[idx, -1, EOS_ID] = 0.0
            return logits

    path_model = _PathModel(VOCAB_SIZE, VOCAB_SIZE, cfg)
    single_src = torch.tensor([[4, 5, 6]])
    greedy_seq = greedy_decode(
        path_model,
        single_src,
        None,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        pad_id=PAD_ID,
        max_len=5,
    )
    beam_seq = beam_search_decode(
        path_model,
        single_src,
        None,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        pad_id=PAD_ID,
        beam_width=2,
        length_penalty=0.6,
        max_len=5,
    )
    assert greedy_seq[0, :2].tolist() == [BOS_ID, 4]
    assert torch.equal(beam_seq, torch.tensor([[BOS_ID, 5, EOS_ID]]))
