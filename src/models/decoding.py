"""Autoregressive decoding algorithms for Seq2SeqTransformer."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.transformer import Seq2SeqTransformer, create_causal_mask


def _length_penalty(length: int, alpha: float) -> float:
    """Compute Google NMT length penalty ``((5 + length) / 6) ** alpha``."""
    return ((5.0 + float(length)) / 6.0) ** alpha


@torch.no_grad()
def greedy_decode(
    model: Seq2SeqTransformer,
    src: torch.Tensor,
    src_key_padding_mask: torch.Tensor | None,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    max_len: int = 128,
) -> torch.Tensor:
    """Autoregressively decode a batch using greedy (argmax) selection.

    Args:
        model: Trained :class:`Seq2SeqTransformer` instance.
        src: Source token IDs of shape ``(B, S)``.
        src_key_padding_mask: Boolean source padding mask of shape ``(B, S)``.
        bos_id: Beginning-of-sequence token ID.
        eos_id: End-of-sequence token ID.
        pad_id: Padding token ID used after a sequence finishes.
        max_len: Maximum total decoded sequence length (including ``bos_id``).

    Returns:
        Decoded token ID tensor of shape ``(B, L)`` with ``1 <= L <= max_len``.
    """
    effective_max_len = min(max_len, model.config.max_seq_len)
    if effective_max_len < 1:
        raise ValueError(f"max_len must be >= 1, got {max_len}.")

    was_training = model.training
    model.eval()
    try:
        batch_size = src.size(0)
        device = src.device

        memory = model.encode(src, src_key_padding_mask=src_key_padding_mask)
        ys = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(effective_max_len - 1):
            tgt_mask = create_causal_mask(ys.size(1), device=device)
            logits = model.decode_step(
                tgt_in=ys,
                memory=memory,
                memory_key_padding_mask=src_key_padding_mask,
                tgt_mask=tgt_mask,
            )
            next_tokens = logits[:, -1, :].argmax(dim=-1)
            next_tokens = torch.where(finished, pad_id, next_tokens)
            ys = torch.cat([ys, next_tokens.unsqueeze(1)], dim=1)
            finished = finished | (next_tokens == eos_id)
            if finished.all():
                break

        return ys
    finally:
        model.train(was_training)


@torch.no_grad()
def beam_search_decode(
    model: Seq2SeqTransformer,
    src: torch.Tensor,
    src_key_padding_mask: torch.Tensor | None,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    beam_width: int = 4,
    length_penalty: float = 0.6,
    max_len: int = 128,
) -> torch.Tensor:
    """Autoregressively decode a batch using beam search with length penalty.

    Args:
        model: Trained :class:`Seq2SeqTransformer` instance.
        src: Source token IDs of shape ``(B, S)``.
        src_key_padding_mask: Boolean source padding mask of shape ``(B, S)``.
        bos_id: Beginning-of-sequence token ID.
        eos_id: End-of-sequence token ID.
        pad_id: Padding token ID used to align variable-length batch outputs.
        beam_width: Number of active beams to retain per step.
        length_penalty: Exponential length penalty ``alpha`` in ``((5 + len)/6)^alpha``.
        max_len: Maximum total decoded sequence length (including ``bos_id``).

    Returns:
        Best decoded token ID tensor of shape ``(B, L)`` with ``1 <= L <= max_len``.
    """
    if beam_width < 1:
        raise ValueError(f"beam_width must be >= 1, got {beam_width}.")

    effective_max_len = min(max_len, model.config.max_seq_len)
    if effective_max_len < 1:
        raise ValueError(f"max_len must be >= 1, got {max_len}.")

    was_training = model.training
    model.eval()
    try:
        batch_size = src.size(0)
        device = src.device
        memory = model.encode(src, src_key_padding_mask=src_key_padding_mask)

        best_sequences: list[torch.Tensor] = []

        for i in range(batch_size):
            mem_i = memory[i : i + 1]
            mask_i = (
                src_key_padding_mask[i : i + 1]
                if src_key_padding_mask is not None
                else None
            )

            beams = torch.full((1, 1), bos_id, dtype=torch.long, device=device)
            beam_scores = torch.zeros(1, dtype=torch.float32, device=device)
            finished_hyps: list[tuple[float, torch.Tensor]] = []

            for _ in range(effective_max_len - 1):
                num_beams = beams.size(0)
                tgt_mask = create_causal_mask(beams.size(1), device=device)
                logits = model.decode_step(
                    tgt_in=beams,
                    memory=mem_i.expand(num_beams, -1, -1),
                    memory_key_padding_mask=(
                        mask_i.expand(num_beams, -1) if mask_i is not None else None
                    ),
                    tgt_mask=tgt_mask,
                )

                log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
                if pad_id != eos_id and 0 <= pad_id < log_probs.size(-1):
                    log_probs[:, pad_id] = float("-inf")

                vocab_size = log_probs.size(-1)
                candidate_scores = beam_scores.unsqueeze(1) + log_probs
                top_k = min(2 * beam_width, num_beams * vocab_size)
                top_scores, top_indices = torch.topk(
                    candidate_scores.reshape(-1), k=top_k
                )

                next_beams: list[torch.Tensor] = []
                next_scores: list[float] = []

                for score, flat_idx in zip(top_scores.tolist(), top_indices.tolist()):
                    if score == float("-inf"):
                        continue
                    beam_idx = flat_idx // vocab_size
                    tok_id = flat_idx % vocab_size
                    seq = torch.cat(
                        [
                            beams[beam_idx],
                            torch.tensor([tok_id], dtype=torch.long, device=device),
                        ]
                    )
                    if tok_id == eos_id:
                        norm_score = score / _length_penalty(seq.size(0), length_penalty)
                        finished_hyps.append((norm_score, seq))
                    else:
                        next_beams.append(seq)
                        next_scores.append(score)
                        if len(next_beams) >= beam_width:
                            break

                if not next_beams:
                    break

                beams = torch.stack(next_beams, dim=0)
                beam_scores = torch.tensor(
                    next_scores, dtype=torch.float32, device=device
                )

                if len(finished_hyps) >= beam_width and length_penalty >= 0.0:
                    best_finished = max(score for score, _ in finished_hyps)
                    upper_bound = beam_scores.max().item() / _length_penalty(
                        effective_max_len, length_penalty
                    )
                    if best_finished >= upper_bound:
                        break

            if finished_hyps:
                best_seq = max(finished_hyps, key=lambda item: item[0])[1]
            else:
                norm_active = beam_scores / _length_penalty(
                    beams.size(1), length_penalty
                )
                best_idx = int(torch.argmax(norm_active).item())
                best_seq = beams[best_idx]

            best_sequences.append(best_seq)

        max_out_len = max(seq.size(0) for seq in best_sequences)
        output = torch.full(
            (batch_size, max_out_len),
            pad_id,
            dtype=torch.long,
            device=device,
        )
        for i, seq in enumerate(best_sequences):
            output[i, : seq.size(0)] = seq

        return output
    finally:
        model.train(was_training)
