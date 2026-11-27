"""CLI script to preprocess Samanantar data and train shared BPE tokenizers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import ParallelTextDataset
from src.data.preprocess import preprocess_samanantar
from src.tokenization.bpe_tokenizer import train_bpe_tokenizer
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess data and train BPE tokenizers.")
    parser.add_argument("--config", type=str, default="configs/pilot.yaml")
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--skip-tokenizers", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = Path(cfg.data.raw_dir)
    proc_dir = Path(cfg.data.processed_dir) / cfg.name
    flores_dir = raw_dir / "flores200"

    for lang in cfg.data.languages:
        lang_out = proc_dir / lang
        if not args.skip_preprocess:
            raw_jsonl = raw_dir / "samanantar" / f"{lang}.jsonl"
            dev_path = flores_dir / f"dev_{lang}.jsonl"
            devtest_path = flores_dir / f"devtest_{lang}.jsonl"
            manifest = preprocess_samanantar(
                raw_jsonl_path=raw_jsonl,
                out_dir=lang_out,
                lang=lang,
                cfg=cfg.data,
                flores_dev_path=dev_path if dev_path.exists() else None,
                flores_devtest_path=devtest_path if devtest_path.exists() else None,
            )
            print(
                f"[{lang}] Preprocessed {manifest['sampled_count']} pairs "
                f"(contamination removed: {manifest['contamination_removed']})."
            )

        if not args.skip_tokenizers:
            ds = ParallelTextDataset(lang_out / "train.jsonl")
            texts = [src for src, _ in ds] + [tgt for _, tgt in ds]
            for vocab_size in cfg.tokenizer.vocab_sizes:
                tok_dir = Path(cfg.tokenizer.output_dir) / cfg.name / lang / f"v{vocab_size}"
                train_bpe_tokenizer(texts, vocab_size=vocab_size, output_dir=tok_dir, cfg=cfg.tokenizer)
                print(f"[{lang}] Trained BPE tokenizer v{vocab_size} -> {tok_dir}")


if __name__ == "__main__":
    main()
