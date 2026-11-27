"""Evaluation runner for INDIC-MT: beam-search decoding, NFC verification, and export."""

from __future__ import annotations

import inspect
import json
import math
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


@torch.no_grad()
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


def export_predictions_jsonl(records: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Export per-sentence evaluation predictions and diagnostics to JSONL."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def export_metrics_json(summary: dict[str, Any], output_path: str | Path) -> Path:
    """Export corpus evaluation metrics and SacreBLEU signatures to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return path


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

    Returns:
        Tuple of ``(summary_metrics_dict, prediction_records_list)``.
    """
    pairs = _normalize_test_pairs(test_pairs)

    if hasattr(model, "eval"):
        model.eval()
    if hasattr(model, "to"):
        model.to(device)

    pad_id = _get_special_token_id(tokenizer, "pad", "<pad>", 0)
    bos_id = _get_special_token_id(tokenizer, "bos", "<bos>", 1)
    eos_id = _get_special_token_id(tokenizer, "eos", "<eos>", 2)
    special_ids = {pad_id, bos_id, eos_id}

    effective_dropout = dropout_p if infer_mode == "perturbed" else 0.0

    src_texts: list[str] = []
    ref_texts: list[str] = []
    hyp_texts: list[str] = []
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

        hyp_ids = _beam_search_decode(
            model=model,
            src_ids=src_ids,
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
            beam_width=eval_cfg.beam_width,
            length_penalty=eval_cfg.length_penalty,
            max_decode_len=eval_cfg.max_decode_len,
            device=device,
        )
        hyp_nfc = _normalize_nfc(
            _decode_ids(tokenizer, hyp_ids, special_ids, skip_special_tokens=True)
        )

        sample_ids.append(sample_id)
        src_texts.append(src_nfc)
        ref_texts.append(ref_nfc)
        hyp_texts.append(hyp_nfc)
        src_token_counts.append(len(src_ids))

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
