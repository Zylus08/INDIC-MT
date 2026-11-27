"""Dynamic token-budget batching and collation for sequence-to-sequence MT."""

from __future__ import annotations

import random
from typing import Iterator, Sequence

import torch
from torch import Tensor
from torch.utils.data import Sampler


class DynamicTokenBatcher(Sampler[list[int]]):
    """Group `(src_ids, tgt_ids)` pairs into length-bucketed token-budget batches.

    Each yielded batch is a list of dataset indices whose padded token count
    ``len(batch) * max_len`` does not exceed ``batch_tokens`` (unless a single
    example alone exceeds ``batch_tokens``, in which case it forms a batch of
    size 1) and whose sentence count does not exceed ``max_batch_sentences``.

    Examples are sorted by sequence length with deterministic epoch-seeded
    tie-breaking, grouped into batches, and the resulting batch order is
    shuffled deterministically for each epoch.
    """

    def __init__(
        self,
        dataset: Sequence[tuple[Sequence[int], Sequence[int]]] | None = None,
        *,
        lengths: Sequence[int] | None = None,
        batch_tokens: int = 4096,
        max_batch_sentences: int = 64,
        max_seq_len: int | None = None,
        seed: int = 42,
        epoch: int = 0,
        shuffle: bool = True,
    ) -> None:
        if batch_tokens <= 0:
            raise ValueError(f"batch_tokens must be positive, got {batch_tokens}")
        if max_batch_sentences <= 0:
            raise ValueError(
                f"max_batch_sentences must be positive, got {max_batch_sentences}"
            )

        if lengths is not None:
            raw_lengths = [int(x) for x in lengths]
        elif dataset is not None:
            raw_lengths = [max(len(src), len(tgt)) for src, tgt in dataset]
        else:
            raise ValueError("Either `dataset` or `lengths` must be provided.")

        if max_seq_len is not None:
            raw_lengths = [min(length, max_seq_len) for length in raw_lengths]

        self.lengths: list[int] = raw_lengths
        self.batch_tokens = batch_tokens
        self.max_batch_sentences = max_batch_sentences
        self.max_seq_len = max_seq_len
        self.seed = seed
        self.epoch = epoch
        self.shuffle = shuffle
        self._batches: list[list[int]] = []
        self._build_batches()

    def set_epoch(self, epoch: int) -> None:
        """Update epoch and deterministically rebuild shuffled batches."""
        self.epoch = epoch
        self._build_batches()

    def _build_batches(self) -> None:
        if not self.lengths:
            self._batches = []
            return

        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))

        if self.shuffle:
            # Deterministic random tie-breaking before length sorting keeps
            # equal-length examples varied across epochs while minimizing padding.
            rng.shuffle(indices)

        indices.sort(key=lambda idx: self.lengths[idx])

        batches: list[list[int]] = []
        current_batch: list[int] = []
        current_max_len = 0

        for idx in indices:
            sample_len = max(1, self.lengths[idx])
            candidate_max_len = max(current_max_len, sample_len)
            candidate_size = len(current_batch) + 1
            candidate_tokens = candidate_size * candidate_max_len

            fits_tokens = candidate_tokens <= self.batch_tokens
            fits_sentences = candidate_size <= self.max_batch_sentences

            if current_batch and (not fits_tokens or not fits_sentences):
                batches.append(current_batch)
                current_batch = [idx]
                current_max_len = sample_len
            else:
                current_batch.append(idx)
                current_max_len = candidate_max_len

        if current_batch:
            batches.append(current_batch)

        if self.shuffle:
            rng.shuffle(batches)

        self._batches = batches

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)


def collate_mt_batch(
    batch: Sequence[tuple[Sequence[int], Sequence[int]]],
    pad_id: int,
    max_seq_len: int | None = None,
) -> dict[str, Tensor]:
    """Collate `(src_ids, tgt_ids)` pairs into padded MT tensors.

    Args:
        batch: Sequence of `(src_ids, tgt_ids)` integer token ID sequences.
            `tgt_ids` is expected to include `<bos>` at index 0 and `<eos>` at the end.
        pad_id: Token ID used for padding.
        max_seq_len: Optional maximum sequence length to truncate `src_ids` and `tgt_ids`.

    Returns:
        Dictionary with:
            - `src`: LongTensor `(B, L_src)`
            - `tgt_in`: LongTensor `(B, L_tgt)` containing `tgt[:-1]`
            - `tgt_out`: LongTensor `(B, L_tgt)` containing `tgt[1:]`
            - `src_pad_mask`: BoolTensor `(B, L_src)` (`True` at padding positions)
            - `tgt_pad_mask`: BoolTensor `(B, L_tgt)` (`True` at padding positions)
    """
    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    src_seqs: list[list[int]] = []
    tgt_in_seqs: list[list[int]] = []
    tgt_out_seqs: list[list[int]] = []

    for src_ids, tgt_ids in batch:
        src = list(src_ids[:max_seq_len] if max_seq_len is not None else src_ids)
        tgt = list(tgt_ids[:max_seq_len] if max_seq_len is not None else tgt_ids)

        if len(tgt) >= 2:
            tgt_in = tgt[:-1]
            tgt_out = tgt[1:]
        elif len(tgt) == 1:
            tgt_in = tgt
            tgt_out = [pad_id]
        else:
            tgt_in = [pad_id]
            tgt_out = [pad_id]

        src_seqs.append(src)
        tgt_in_seqs.append(tgt_in)
        tgt_out_seqs.append(tgt_out)

    batch_size = len(batch)
    max_src_len = max(1, max(len(s) for s in src_seqs))
    max_tgt_len = max(1, max(len(t) for t in tgt_in_seqs))

    src_tensor = torch.full((batch_size, max_src_len), pad_id, dtype=torch.long)
    tgt_in_tensor = torch.full((batch_size, max_tgt_len), pad_id, dtype=torch.long)
    tgt_out_tensor = torch.full((batch_size, max_tgt_len), pad_id, dtype=torch.long)

    for i, (src, t_in, t_out) in enumerate(zip(src_seqs, tgt_in_seqs, tgt_out_seqs)):
        if src:
            src_tensor[i, : len(src)] = torch.tensor(src, dtype=torch.long)
        if t_in:
            tgt_in_tensor[i, : len(t_in)] = torch.tensor(t_in, dtype=torch.long)
        if t_out:
            tgt_out_tensor[i, : len(t_out)] = torch.tensor(t_out, dtype=torch.long)

    src_pad_mask = src_tensor.eq(pad_id)
    tgt_pad_mask = tgt_in_tensor.eq(pad_id)

    return {
        "src": src_tensor,
        "tgt_in": tgt_in_tensor,
        "tgt_out": tgt_out_tensor,
        "src_pad_mask": src_pad_mask,
        "tgt_pad_mask": tgt_pad_mask,
    }
