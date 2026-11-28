"""Evaluation runner for INDIC-MT: beam-search decoding, NFC verification, and export."""

from __future__ import annotations

from contextlib import nullcontext
import inspect
import json
import math
import os
import unicodedata
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn.functional as F

from src.evaluation.metrics import (
    compute_corpus_bleu,
    compute_corpus_chrfpp,
    compute_sentence_diagnostics,
    compute_text_fertility,
)
from src.models.decoding import beam_search_decode
from src.utils.config import EvaluationConfig, InferMode


def _normalize_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _get_special_token_id(tokenizer: Any, name: str, token_str: str, default: int) -> int:
    attr_id = getattr(tokenizer, f"{name}_id", None)
    if isinstance(attr_id, int):
        return attr_id
    token_to_id = getattr(tokenizer, "token_to_id", None)
    if callable(token_to_id):
        resolved = token_to_id(token_str)
        if isinstance(resolved, int):
            return resolved
    return default


def _extract_ids(encoded: Any) -> list[int]:
    if hasattr(encoded, "ids"):
        return [int(x) for x in encoded.ids]
    return [int(x) for x in encoded]


def _encode_source(
    tokenizer: Any,
    text_nfc: str,
    infer_mode: InferMode,
    dropout_p: float,
    seed: int,
) -> list[int]:
    if infer_mode not in ("canonical", "perturbed"):
        raise ValueError(f"Unsupported infer_mode: {infer_mode!r}")

    if infer_mode == "canonical":
        if callable(getattr(tokenizer, "encode_canonical", None)):
            return _extract_ids(tokenizer.encode_canonical(text_nfc))
        return _extract_ids(tokenizer.encode(text_nfc))

    if callable(getattr(tokenizer, "encode_perturbed", None)):
        return _extract_ids(
            tokenizer.encode_perturbed(text_nfc, dropout_p=dropout_p, seed=seed)
        )

    encode_fn = tokenizer.encode
    sig = inspect.signature(encode_fn)
    kwargs: dict[str, Any] = {}
    if "dropout_p" in sig.parameters:
        kwargs["dropout_p"] = dropout_p
    if "seed" in sig.parameters:
        kwargs["seed"] = seed
    return _extract_ids(encode_fn(text_nfc, **kwargs))


def _decode_ids(
    tokenizer: Any,
    ids: list[int],
    special_ids: set[int],
    skip_special_tokens: bool = True,
) -> str:
    filtered = [i for i in ids if not (skip_special_tokens and i in special_ids)]
    decode_fn = tokenizer.decode
    sig = inspect.signature(decode_fn)
    if "skip_special_tokens" in sig.parameters:
        return str(decode_fn(filtered, skip_special_tokens=skip_special_tokens))
    return str(decode_fn(filtered))


def _verify_nfc_roundtrip(
    tokenizer: Any,
    src_nfc: str,
    src_ids: list[int],
    special_ids: set[int],
    sample_id: str | int,
    strict: bool = True,
) -> bool:
    roundtrip = _decode_ids(tokenizer, src_ids, special_ids, skip_special_tokens=True)
    roundtrip_nfc = _normalize_nfc(roundtrip)
    is_exact = roundtrip_nfc == src_nfc
    if strict and not is_exact:
        raise ValueError(
            f"Exact NFC round-trip failed for sample id={sample_id!r}: "
            f"expected {src_nfc!r}, got {roundtrip_nfc!r}."
        )
    return is_exact


def _normalize_test_pairs(
    test_pairs: Iterable[dict[str, Any] | tuple[str, str]],
) -> list[tuple[str | int, str, str]]:
    normalized: list[tuple[str | int, str, str]] = []
    for idx, item in enumerate(test_pairs):
        if isinstance(item, dict):
            sample_id = item.get("id", idx)
            src = item.get("src", item.get("source"))
            ref = item.get("ref", item.get("tgt", item.get("target")))
            if src is None or ref is None:
                raise KeyError(
                    f"Test pair at index {idx} must contain 'src'/'ref' (or 'tgt') keys."
                )
            normalized.append((sample_id, _normalize_nfc(str(src)), _normalize_nfc(str(ref))))
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            src, ref = item
            normalized.append((idx, _normalize_nfc(str(src)), _normalize_nfc(str(ref))))
        else:
            raise TypeError(
                f"Unsupported test pair format at index {idx}: {type(item).__name__}"
            )
    if not normalized:
        raise ValueError("test_pairs must be non-empty.")
    return normalized


def _length_penalty_factor(seq_len: int, alpha: float) -> float:
    if alpha == 0.0:
        return 1.0
    return ((5.0 + seq_len) / 6.0) ** alpha


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, tuple):
        return output[0]
    return output


def _supports_fast_beam_search(model: Any) -> bool:
    """Return True if model implements encode() and decode_step() for batched decoding."""
    return callable(getattr(model, "encode", None)) and callable(
        getattr(model, "decode_step", None)
    )


def _trim_decoded_sequence(
    seq: list[int],
    bos_id: int,
    eos_id: int,
    pad_id: int,
) -> list[int]:
    """Strip leading <bos> and truncate at first <eos> or <pad>."""
    if seq and seq[0] == bos_id:
        seq = seq[1:]
    if eos_id in seq:
        seq = seq[: seq.index(eos_id)]
    if pad_id != eos_id and pad_id in seq:
        seq = seq[: seq.index(pad_id)]
    return seq


def _resolve_autocast_context(
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> Any:
    """Return an autocast context on CUDA and a no-op context on CPU."""
    if device.type != "cuda":
        return nullcontext()
    if amp_dtype is None:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.amp.autocast("cuda", dtype=amp_dtype)


def _build_padded_src_batch(
    batch_seqs: list[list[int]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch of source token ID lists on CPU and transfer once to device."""
    max_src_len = max(1, max(len(seq) for seq in batch_seqs))
    src_cpu = torch.full((len(batch_seqs), max_src_len), pad_id, dtype=torch.long)
    for row_idx, seq in enumerate(batch_seqs):
        if seq:
            src_cpu[row_idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    src_tensor = src_cpu.to(device, non_blocking=(device.type == "cuda"))
    src_key_padding_mask = src_tensor.eq(pad_id)
    return src_tensor, src_key_padding_mask


@torch.inference_mode()
def _beam_search_decode(
    model: Any,
    src_ids: list[int],
    bos_id: int,
    eos_id: int,
    pad_id: int,
    beam_width: int,
    length_penalty: float,
    max_decode_len: int,
    device: str | torch.device,
) -> list[int]:
    """Run fixed beam-search decoding for a single source sequence."""
    if beam_width < 1:
        raise ValueError(f"beam_width must be >= 1, got {beam_width}.")
    if max_decode_len < 1:
        raise ValueError(f"max_decode_len must be >= 1, got {max_decode_len}.")

    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
    has_enc_dec = callable(getattr(model, "encode", None)) and callable(
        getattr(model, "decode", None)
    )
    memory = None
    if has_enc_dec:
        src_pad_mask = src_tensor.eq(pad_id)
        enc_sig = inspect.signature(model.encode)
        if "src_key_padding_mask" in enc_sig.parameters:
            memory = model.encode(src_tensor, src_key_padding_mask=src_pad_mask)
        else:
            memory = model.encode(src_tensor)

    # Each beam is (token_ids, cumulative_log_prob)
    active: list[tuple[list[int], float]] = [([bos_id], 0.0)]
    completed: list[tuple[list[int], float]] = []

    for _ in range(max_decode_len):
        if not active:
            break

        tgt_tensor = torch.tensor(
            [seq for seq, _ in active], dtype=torch.long, device=device
        )
        if has_enc_dec and memory is not None:
            mem_expanded = memory.expand(len(active), -1, -1)
            dec_sig = inspect.signature(model.decode)
            if "memory_key_padding_mask" in dec_sig.parameters:
                src_pad_mask = src_tensor.eq(pad_id).expand(len(active), -1)
                logits = _extract_logits(
                    model.decode(tgt_tensor, mem_expanded, memory_key_padding_mask=src_pad_mask)
                )
            else:
                logits = _extract_logits(model.decode(tgt_tensor, mem_expanded))
        else:
            src_expanded = src_tensor.expand(len(active), -1)
            logits = _extract_logits(model(src_expanded, tgt_tensor))

        next_log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
        vocab_size = next_log_probs.size(-1)
        top_k = min(beam_width * 2, vocab_size)

        candidates: list[tuple[list[int], float]] = []
        for beam_idx, (seq, score) in enumerate(active):
            vals, idxs = torch.topk(next_log_probs[beam_idx], k=top_k)
            for log_p, tok_id in zip(vals.tolist(), idxs.tolist()):
                candidates.append((seq + [tok_id], score + float(log_p)))

        candidates.sort(
            key=lambda item: item[1] / _length_penalty_factor(len(item[0]) - 1, length_penalty),
            reverse=True,
        )

        next_active: list[tuple[list[int], float]] = []
        for seq, raw_score in candidates:
            if seq[-1] == eos_id:
                norm_score = raw_score / _length_penalty_factor(len(seq) - 1, length_penalty)
                completed.append((seq, norm_score))
            else:
                next_active.append((seq, raw_score))
                if len(next_active) == beam_width:
                    break

        active = next_active
        if len(completed) >= beam_width and active:
            best_completed = max(s for _, s in completed)
            best_possible_active = max(
                raw_s / _length_penalty_factor(len(seq) - 1, length_penalty)
                for seq, raw_s in active
            )
            if best_completed >= best_possible_active:
                break

    if completed:
        best_seq = max(completed, key=lambda item: item[1])[0]
    else:
        best_seq = max(
            active,
            key=lambda item: item[1] / _length_penalty_factor(len(item[0]) - 1, length_penalty),
        )[0]

    # Strip leading <bos> and trailing <eos> if present
    out = best_seq[1:] if best_seq and best_seq[0] == bos_id else best_seq
    if out and out[-1] == eos_id:
        out = out[:-1]
    return out


def _atomic_write_file(output_path: str | Path, write_fn: Any) -> Path:
    """Atomically write a text file via a sibling .tmp file, fsync, and os.replace."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            write_fn(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return path


def export_predictions_jsonl(records: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Atomically export per-sentence evaluation predictions and diagnostics to JSONL."""
    def _write(f: Any) -> None:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return _atomic_write_file(output_path, _write)


def export_metrics_json(summary: dict[str, Any], output_path: str | Path) -> Path:
    """Atomically export corpus evaluation metrics and SacreBLEU signatures to JSON."""
    def _write(f: Any) -> None:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return _atomic_write_file(output_path, _write)


def evaluate_condition(
    model: Any,
    tokenizer: Any,
    test_pairs: Iterable[dict[str, Any] | tuple[str, str]],
    infer_mode: InferMode,
    eval_cfg: EvaluationConfig,
    dropout_p: float = 0.1,
    perturbation_seed: int = 42,
    device: str | torch.device = "cpu",
    *,
    prediction_path: str | Path | None = None,
    metrics_path: str | Path | None = None,
    eval_id: str | None = None,
    strict_nfc_roundtrip: bool = True,
    amp_dtype: torch.dtype | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a trained model under canonical or perturbed inference tokenization.

    Args:
        model: Sequence-to-sequence PyTorch model.
        tokenizer: Tokenizer supporting canonical (and optionally perturbed) encoding/decoding.
        test_pairs: Iterable of ``(src, ref)`` tuples or dicts with ``src``/``ref`` (and optional ``id``).
        infer_mode: ``"canonical"`` or ``"perturbed"``.
        eval_cfg: ``EvaluationConfig`` controlling beam search and output directories.
        dropout_p: BPE-dropout probability used when ``infer_mode == "perturbed"``.
        perturbation_seed: Base seed for deterministic perturbed tokenization.
        device: Torch device for inference.
        prediction_path: Optional explicit path for JSONL prediction export.
        metrics_path: Optional explicit path for JSON metrics export.
        eval_id: Optional evaluation run identifier used to derive default export paths.
        strict_nfc_roundtrip: Whether to raise ValueError on NFC round-trip mismatch.
        amp_dtype: Optional CUDA autocast dtype (defaults to bfloat16 if supported else float16).

    Returns:
        Tuple of ``(summary_metrics_dict, prediction_records_list)``.
    """
    if eval_cfg.beam_width < 1:
        raise ValueError(f"beam_width must be >= 1, got {eval_cfg.beam_width}.")
    if eval_cfg.max_decode_len < 1:
        raise ValueError(f"max_decode_len must be >= 1, got {eval_cfg.max_decode_len}.")

    pairs = _normalize_test_pairs(test_pairs)
    device_obj = torch.device(device)

    if hasattr(model, "eval"):
        model.eval()
    if hasattr(model, "to"):
        model.to(device_obj)

    pad_id = _get_special_token_id(tokenizer, "pad", "<pad>", 0)
    bos_id = _get_special_token_id(tokenizer, "bos", "<bos>", 1)
    eos_id = _get_special_token_id(tokenizer, "eos", "<eos>", 2)
    special_ids = {pad_id, bos_id, eos_id}

    effective_dropout = dropout_p if infer_mode == "perturbed" else 0.0

    src_texts: list[str] = []
    ref_texts: list[str] = []
    src_id_lists: list[list[int]] = []
    src_token_counts: list[int] = []
    sample_ids: list[str | int] = []
    roundtrip_passes = 0

    for idx, (sample_id, src_nfc, ref_nfc) in enumerate(pairs):
        src_ids = _encode_source(
            tokenizer=tokenizer,
            text_nfc=src_nfc,
            infer_mode=infer_mode,
            dropout_p=effective_dropout,
            seed=perturbation_seed + idx,
        )
        if _verify_nfc_roundtrip(
            tokenizer=tokenizer,
            src_nfc=src_nfc,
            src_ids=src_ids,
            special_ids=special_ids,
            sample_id=sample_id,
            strict=strict_nfc_roundtrip,
        ):
            roundtrip_passes += 1

        sample_ids.append(sample_id)
        src_texts.append(src_nfc)
        ref_texts.append(ref_nfc)
        src_id_lists.append(src_ids)
        src_token_counts.append(sum(1 for t in src_ids if t not in special_ids))

    num_samples = len(pairs)
    batch_size = max(1, int(eval_cfg.batch_size))
    # Sort by source length to minimize padding waste, then restore original order.
    sorted_indices = sorted(range(num_samples), key=lambda i: len(src_id_lists[i]))
    hyp_id_lists: list[list[int]] = [[] for _ in range(num_samples)]

    use_fast_decode = _supports_fast_beam_search(model)
    autocast_ctx = _resolve_autocast_context(device_obj, amp_dtype=amp_dtype)

    with torch.inference_mode(), autocast_ctx:
        if use_fast_decode:
            for start in range(0, num_samples, batch_size):
                batch_indices = sorted_indices[start : start + batch_size]
                batch_seqs = [src_id_lists[i] for i in batch_indices]
                src_tensor, src_key_padding_mask = _build_padded_src_batch(
                    batch_seqs, pad_id=pad_id, device=device_obj
                )
                decoded_batch = beam_search_decode(
                    model=model,
                    src=src_tensor,
                    src_key_padding_mask=src_key_padding_mask,
                    bos_id=bos_id,
                    eos_id=eos_id,
                    pad_id=pad_id,
                    beam_width=eval_cfg.beam_width,
                    length_penalty=eval_cfg.length_penalty,
                    max_len=eval_cfg.max_decode_len,
                )
                # Single CPU-GPU sync per batch.
                decoded_rows = decoded_batch.detach().cpu().tolist()
                for orig_idx, row_ids in zip(batch_indices, decoded_rows):
                    hyp_id_lists[orig_idx] = _trim_decoded_sequence(
                        row_ids, bos_id=bos_id, eos_id=eos_id, pad_id=pad_id
                    )
        else:
            for orig_idx in sorted_indices:
                hyp_id_lists[orig_idx] = _beam_search_decode(
                    model=model,
                    src_ids=src_id_lists[orig_idx],
                    bos_id=bos_id,
                    eos_id=eos_id,
                    pad_id=pad_id,
                    beam_width=eval_cfg.beam_width,
                    length_penalty=eval_cfg.length_penalty,
                    max_decode_len=eval_cfg.max_decode_len,
                    device=device_obj,
                )

    hyp_texts = [
        _normalize_nfc(
            _decode_ids(tokenizer, hyp_ids, special_ids, skip_special_tokens=True)
        )
        for hyp_ids in hyp_id_lists
    ]

    bleu_res = compute_corpus_bleu(hyp_texts, ref_texts)
    chrfpp_res = compute_corpus_chrfpp(hyp_texts, ref_texts)
    sent_diags = compute_sentence_diagnostics(hyp_texts, ref_texts)
    src_fertility = compute_text_fertility(src_token_counts, src_texts)

    records: list[dict[str, Any]] = []
    for sample_id, src, ref, hyp, tok_cnt, diag in zip(
        sample_ids, src_texts, ref_texts, hyp_texts, src_token_counts, sent_diags
    ):
        records.append(
            {
                "id": sample_id,
                "src": src,
                "ref": ref,
                "hyp": hyp,
                "src_tokens": tok_cnt,
                "sentence_bleu": diag["sentence_bleu"],
                "sentence_chrfpp": diag["sentence_chrfpp"],
            }
        )

    summary: dict[str, Any] = {
        "eval_id": eval_id,
        "infer_mode": infer_mode,
        "num_samples": len(records),
        "dropout_p": effective_dropout,
        "perturbation_seed": perturbation_seed,
        "beam_width": eval_cfg.beam_width,
        "length_penalty": eval_cfg.length_penalty,
        "max_decode_len": eval_cfg.max_decode_len,
        "nfc_roundtrip_verified": roundtrip_passes == len(records),
        "src_fertility": src_fertility,
        "bleu": bleu_res,
        "chrfpp": chrfpp_res,
        "signatures": {
            "bleu": bleu_res["signature"],
            "chrfpp": chrfpp_res["signature"],
        },
    }

    if prediction_path is None and eval_id is not None:
        prediction_path = Path(eval_cfg.predictions_dir) / f"{eval_id}.jsonl"
    if metrics_path is None and eval_id is not None:
        metrics_path = Path(eval_cfg.metrics_dir) / f"{eval_id}.json"

    if prediction_path is not None:
        export_predictions_jsonl(records, prediction_path)
    if metrics_path is not None:
        export_metrics_json(summary, metrics_path)

    return summary, records
