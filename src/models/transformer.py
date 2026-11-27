"""Encoder-Decoder Transformer architecture for Indic Machine Translation.

Implements a clean, educational PyTorch Seq2Seq Transformer configurable via
:class:`src.utils.config.ModelConfig`, with sinusoidal positional encoding,
optional embedding/output weight tying, explicit padding and causal masks, and
incremental decoding helpers.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.utils.config import ModelConfig


def create_padding_mask(seq: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Create a boolean key-padding mask where ``True`` marks pad positions.

    Args:
        seq: Token ID tensor of shape ``(B, L)``.
        pad_id: Integer ID of the padding token.

    Returns:
        Boolean tensor of shape ``(B, L)`` with ``True`` at padded positions.
    """
    return seq == pad_id


def create_causal_mask(
    size: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Create an upper-triangular boolean causal mask for autoregressive decoding.

    Positions with ``True`` are masked out (cannot attend to future tokens).

    Args:
        size: Target sequence length ``T``.
        device: Target device for the mask tensor.

    Returns:
        Boolean tensor of shape ``(T, T)`` where ``mask[i, j]`` is ``True``
        for all ``j > i``.
    """
    return torch.triu(
        torch.ones((size, size), device=device, dtype=torch.bool),
        diagonal=1,
    )


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding as introduced in Vaswani et al. (2017)."""

    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])

        # Shape (1, max_len, d_model) for broadcasting across batch dimension.
        self.register_buffer("pe", pe.unsqueeze(0), persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encodings to token embeddings.

        Args:
            x: Embedded tensor of shape ``(B, L, d_model)``.

        Returns:
            Position-encoded tensor of shape ``(B, L, d_model)``.
        """
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.pe.size(1)}."
            )
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class Seq2SeqTransformer(nn.Module):
    """Encoder-Decoder Transformer for sequence-to-sequence machine translation."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int | None = None,
        config: ModelConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = (
            src_vocab_size if tgt_vocab_size is None else tgt_vocab_size
        )

        if self.config.tie_embeddings and self.src_vocab_size != self.tgt_vocab_size:
            raise ValueError(
                "tie_embeddings=True requires src_vocab_size == tgt_vocab_size "
                f"(got {self.src_vocab_size} vs {self.tgt_vocab_size})."
            )

        d_model = self.config.d_model
        self.embed_scale = math.sqrt(d_model)

        self.src_embedding = nn.Embedding(self.src_vocab_size, d_model)
        if self.config.tie_embeddings:
            self.tgt_embedding = self.src_embedding
        else:
            self.tgt_embedding = nn.Embedding(self.tgt_vocab_size, d_model)

        self.pos_encoding = PositionalEncoding(
            d_model=d_model,
            dropout=self.config.dropout,
            max_len=self.config.max_seq_len,
        )

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=self.config.nhead,
            num_encoder_layers=self.config.num_encoder_layers,
            num_decoder_layers=self.config.num_decoder_layers,
            dim_feedforward=self.config.dim_feedforward,
            dropout=self.config.dropout,
            batch_first=True,
        )

        self.output_projection = nn.Linear(d_model, self.tgt_vocab_size, bias=False)
        self._init_parameters()

        if self.config.tie_output_projection:
            self.output_projection.weight = self.tgt_embedding.weight

    def _init_parameters(self) -> None:
        """Initialize weights with Xavier uniform for linear layers and scaled normal for embeddings."""
        for name, param in self.named_parameters():
            if "embedding" in name:
                nn.init.normal_(param, mean=0.0, std=self.config.d_model ** -0.5)
            elif param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def encode(
        self,
        src: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode source token IDs into contextualized memory representations.

        Args:
            src: Source token IDs of shape ``(B, S)``.
            src_key_padding_mask: Boolean padding mask of shape ``(B, S)``.

        Returns:
            Encoder memory tensor of shape ``(B, S, d_model)``.
        """
        src_emb = self.pos_encoding(self.src_embedding(src) * self.embed_scale)
        return self.transformer.encoder(
            src_emb,
            src_key_padding_mask=src_key_padding_mask,
        )

    def decode_step(
        self,
        tgt_in: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode target prefix given encoder memory and return vocabulary logits.

        Args:
            tgt_in: Target input token IDs of shape ``(B, T)``.
            memory: Encoder memory tensor of shape ``(B, S, d_model)``.
            memory_key_padding_mask: Boolean source padding mask of shape ``(B, S)``.
            tgt_mask: Boolean causal mask of shape ``(T, T)``. If ``None``,
                a causal mask is created automatically.
            tgt_key_padding_mask: Optional boolean target padding mask of shape ``(B, T)``.

        Returns:
            Logits tensor of shape ``(B, T, tgt_vocab_size)``.
        """
        if tgt_mask is None:
            tgt_mask = create_causal_mask(tgt_in.size(1), device=tgt_in.device)

        tgt_emb = self.pos_encoding(self.tgt_embedding(tgt_in) * self.embed_scale)
        dec_out = self.transformer.decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.output_projection(dec_out)

    def forward(
        self,
        src: torch.Tensor,
        tgt_in: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run full encoder-decoder forward pass and return logits ``(B, T, V)``."""
        if tgt_mask is None:
            tgt_mask = create_causal_mask(tgt_in.size(1), device=tgt_in.device)

        memory = self.encode(src, src_key_padding_mask=src_key_padding_mask)
        return self.decode_step(
            tgt_in=tgt_in,
            memory=memory,
            memory_key_padding_mask=src_key_padding_mask,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )

    @staticmethod
    def compute_loss(
        logits: torch.Tensor,
        tgt_out: torch.Tensor,
        pad_id: int,
        label_smoothing: float = 0.0,
    ) -> torch.Tensor:
        """Compute token-level cross-entropy loss ignoring ``pad_id``.

        Args:
            logits: Model output logits of shape ``(B, T, V)``.
            tgt_out: Ground-truth target token IDs of shape ``(B, T)``.
            pad_id: Padding token ID to ignore in the loss.
            label_smoothing: Label smoothing factor in ``[0.0, 1.0)``.

        Returns:
            Scalar cross-entropy loss tensor.
        """
        criterion = nn.CrossEntropyLoss(
            ignore_index=pad_id,
            label_smoothing=label_smoothing,
        )
        return criterion(
            logits.reshape(-1, logits.size(-1)),
            tgt_out.reshape(-1),
        )
