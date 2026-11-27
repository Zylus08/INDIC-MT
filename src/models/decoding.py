"""Autoregressive decoding algorithms for Seq2SeqTransformer."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.transformer import Seq2SeqTransformer, create_causal_mask


def _length_penalty(length: int, alpha: float) -> float:
    """Compute Google NMT length penalty ``((5 + length) / 6) ** alpha``."""
    return ((5.0 + float(length)) / 6.0) ** alpha


@torch.inference_mode()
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


def _update_beam_step(
    beams: torch.Tensor,
    top_scores: torch.Tensor,
    top_indices: torch.Tensor,
    vocab_size: int,
    beam_width: int,
    eos_id: int,
    length_penalty: float,
    effective_max_len: int,
    best_finished_score: torch.Tensor,
    best_finished_len: torch.Tensor,
    best_finished_seq: torch.Tensor,
    finished_count: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select next active beams and update best finished hypotheses on-device."""
    batch_size, _, cur_len = beams.shape
    new_len = cur_len + 1
    device = beams.device

    tok_ids = top_indices % vocab_size
    is_valid = top_scores > float("-inf")
    is_eos = tok_ids == eos_id
    is_active = is_valid & (~is_eos)
    active_cumsum = is_active.cumsum(dim=-1)

    # Match sequential top-2K scan that stops once `beam_width` active beams are found.
    keep_eos = is_valid & is_eos & (active_cumsum < beam_width)
    keep_active = is_active & (active_cumsum <= beam_width)

    finished_count.add_(keep_eos.sum(dim=-1))

    lp_new = _length_penalty(new_len, length_penalty)
    eos_norm_scores = torch.where(keep_eos, top_scores / lp_new, float("-inf"))
    step_best_eos_score, step_best_eos_pos = eos_norm_scores.max(dim=-1)
    improved = step_best_eos_score > best_finished_score

    best_finished_score.copy_(
        torch.where(improved, step_best_eos_score, best_finished_score)
    )
    best_finished_len.copy_(torch.where(improved, new_len, best_finished_len))

    win_flat_idx = top_indices.gather(1, step_best_eos_pos.unsqueeze(1)).squeeze(1)
    win_beam_idx = win_flat_idx // vocab_size
    win_prefix = beams.gather(
        1, win_beam_idx.view(batch_size, 1, 1).expand(batch_size, 1, cur_len)
    ).squeeze(1)
    eos_col = torch.full((batch_size, 1), eos_id, dtype=torch.long, device=device)
    cand_seq = torch.cat([win_prefix, eos_col], dim=-1)
    best_finished_seq[:, :new_len] = torch.where(
        improved.unsqueeze(1), cand_seq, best_finished_seq[:, :new_len]
    )

    active_scores = torch.where(keep_active, top_scores, float("-inf"))
    if active_scores.size(1) < beam_width:
        pad_cols = beam_width - active_scores.size(1)
        active_scores = F.pad(active_scores, (0, pad_cols), value=float("-inf"))
        top_indices_padded = F.pad(top_indices, (0, pad_cols), value=0)
    else:
        top_indices_padded = top_indices

    next_beam_scores, active_pos = torch.topk(active_scores, k=beam_width, dim=-1)
    next_flat_indices = top_indices_padded.gather(1, active_pos)
    next_beam_idx = next_flat_indices // vocab_size
    next_tok_id = next_flat_indices % vocab_size

    prev_beams = beams.gather(
        1, next_beam_idx.unsqueeze(-1).expand(batch_size, beam_width, cur_len)
    )
    next_beams = torch.cat([prev_beams, next_tok_id.unsqueeze(-1)], dim=-1)

    no_active = next_beam_scores[:, 0] == float("-inf")
    if length_penalty >= 0.0:
        upper_bound = next_beam_scores[:, 0] / _length_penalty(
            effective_max_len, length_penalty
        )
        early_stop = (finished_count >= beam_width) & (
            best_finished_score >= upper_bound
        )
        batch_done = no_active | early_stop
    else:
        batch_done = no_active

    next_beam_scores = torch.where(
        batch_done.unsqueeze(1), float("-inf"), next_beam_scores
    )
    return next_beams, next_beam_scores, batch_done


@torch.inference_mode()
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

        if effective_max_len == 1:
            return torch.full(
                (batch_size, 1), bos_id, dtype=torch.long, device=device
            )

        best_finished_score = torch.full(
            (batch_size,), float("-inf"), dtype=torch.float32, device=device
        )
        best_finished_len = torch.zeros(batch_size, dtype=torch.long, device=device)
        best_finished_seq = torch.full(
            (batch_size, effective_max_len),
            pad_id,
            dtype=torch.long,
            device=device,
        )
        finished_count = torch.zeros(batch_size, dtype=torch.long, device=device)

        # Step 0: only 1 beam ([bos_id]) per batch item.
        beams = torch.full(
            (batch_size, 1, 1), bos_id, dtype=torch.long, device=device
        )
        tgt_mask = create_causal_mask(1, device=device)
        logits = model.decode_step(
            tgt_in=beams.squeeze(1),
            memory=memory,
            memory_key_padding_mask=src_key_padding_mask,
            tgt_mask=tgt_mask,
        )
        log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
        vocab_size = log_probs.size(-1)
        if pad_id != eos_id and 0 <= pad_id < vocab_size:
            log_probs[:, pad_id] = float("-inf")

        top_k0 = min(2 * beam_width, vocab_size)
        top_scores0, top_indices0 = torch.topk(log_probs, k=top_k0, dim=-1)
        beams, beam_scores, batch_done = _update_beam_step(
            beams=beams,
            top_scores=top_scores0,
            top_indices=top_indices0,
            vocab_size=vocab_size,
            beam_width=beam_width,
            eos_id=eos_id,
            length_penalty=length_penalty,
            effective_max_len=effective_max_len,
            best_finished_score=best_finished_score,
            best_finished_len=best_finished_len,
            best_finished_seq=best_finished_seq,
            finished_count=finished_count,
        )

        if not batch_done.all() and effective_max_len > 2:
            src_len = memory.size(1)
            d_model = memory.size(2)
            memory_exp = (
                memory.unsqueeze(1)
                .expand(batch_size, beam_width, src_len, d_model)
                .reshape(batch_size * beam_width, src_len, d_model)
            )
            mask_exp = (
                src_key_padding_mask.unsqueeze(1)
                .expand(batch_size, beam_width, src_len)
                .reshape(batch_size * beam_width, src_len)
                if src_key_padding_mask is not None
                else None
            )
            top_k = min(2 * beam_width, beam_width * vocab_size)

            for step in range(1, effective_max_len - 1):
                cur_len = step + 1
                tgt_mask = create_causal_mask(cur_len, device=device)
                logits = model.decode_step(
                    tgt_in=beams.reshape(batch_size * beam_width, cur_len),
                    memory=memory_exp,
                    memory_key_padding_mask=mask_exp,
                    tgt_mask=tgt_mask,
                )
                log_probs = F.log_softmax(logits[:, -1, :], dim=-1).view(
                    batch_size, beam_width, vocab_size
                )
                if pad_id != eos_id and 0 <= pad_id < vocab_size:
                    log_probs[..., pad_id] = float("-inf")

                candidate_scores = beam_scores.unsqueeze(-1) + log_probs
                top_scores, top_indices = torch.topk(
                    candidate_scores.reshape(batch_size, -1), k=top_k, dim=-1
                )
                beams, beam_scores, batch_done = _update_beam_step(
                    beams=beams,
                    top_scores=top_scores,
                    top_indices=top_indices,
                    vocab_size=vocab_size,
                    beam_width=beam_width,
                    eos_id=eos_id,
                    length_penalty=length_penalty,
                    effective_max_len=effective_max_len,
                    best_finished_score=best_finished_score,
                    best_finished_len=best_finished_len,
                    best_finished_seq=best_finished_seq,
                    finished_count=finished_count,
                )
                if batch_done.all():
                    break

        has_finished = finished_count > 0
        if has_finished.all():
            max_out_len = int(best_finished_len.max().item())
            return best_finished_seq[:, :max_out_len]

        norm_active = beam_scores / _length_penalty(beams.size(-1), length_penalty)
        best_active_idx = norm_active.argmax(dim=-1)
        batch_indices = torch.arange(batch_size, device=device)
        active_best = beams[batch_indices, best_active_idx]

        max_out_len = beams.size(-1)
        return torch.where(
            has_finished.unsqueeze(1),
            best_finished_seq[:, :max_out_len],
            active_best,
        )
    finally:
        model.train(was_training)
