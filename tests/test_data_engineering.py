"""Comprehensive unit tests for data preprocessing, FLORES loading, and datasets."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest
from torch.utils.data import DataLoader

from src.data.dataset import ParallelTextDataset, load_flores_split
from src.data.preprocess import (
    normalize_text,
    passes_length_filter,
    preprocess_samanantar,
)
from src.utils.config import DataConfig, load_config


def _write_jsonl(path: Path, records: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class TestNormalizeText:
    """Tests for Unicode NFC normalization and whitespace collapsing."""

    @pytest.mark.parametrize(
        "decomposed,expected_nfc",
        [
            # Devanagari: न + nukta -> ऩ (composes), क़ -> क + nukta (NFC exclusion)
            ("\u0928\u093c\u0958", "\u0929\u0915\u093c"),
            # Tamil: ஒ + ௗ -> ஔ, க + ெ + ா -> கொ
            ("\u0b92\u0bd7 \u0b95\u0bc6\u0bbe", "\u0b94 \u0b95\u0bca"),
            # Bengali: ব + ে + া -> বো (composes), ড় -> ড + nukta (NFC exclusion)
            ("\u09dc \u09ac\u09c7\u09be", "\u09a1\u09bc \u09ac\u09cb"),
            # Combining Latin acute accent
            ("cafe\u0301", "caf\u00e9"),
        ],
    )
    def test_nfc_indic_and_latin(self, decomposed: str, expected_nfc: str) -> None:
        result = normalize_text(decomposed, form="NFC")
        assert result == expected_nfc
        assert unicodedata.is_normalized("NFC", result)

    def test_whitespace_stripping_and_collapsing(self) -> None:
        raw = "  hello\t\tworld \n\n this   is\r\na   test \u00a0 "
        assert normalize_text(raw) == "hello world this is a test"


class TestPassesLengthFilter:
    """Tests for character, word, and length-ratio filtering."""

    def test_valid_pair_passes(self) -> None:
        cfg = DataConfig()
        assert passes_length_filter("Hello world", "नमस्ते दुनिया", cfg)

    def test_min_max_chars(self) -> None:
        cfg = DataConfig(min_chars=5, max_chars=20)
        assert not passes_length_filter("hi", "नमस्ते", cfg)
        assert not passes_length_filter("hello", "a" * 21, cfg)
        assert passes_length_filter("hello", "world", cfg)

    def test_min_max_words(self) -> None:
        cfg = DataConfig(min_words=2, max_words=5, max_chars=200)
        assert not passes_length_filter("hello", "नमस्ते दुनिया", cfg)
        assert not passes_length_filter("one two three four five six", "एक दो तीन", cfg)
        assert passes_length_filter("one two", "एक दो", cfg)

    def test_max_length_ratio(self) -> None:
        cfg = DataConfig(min_chars=1, min_words=1, max_words=50, max_length_ratio=3.0)
        assert passes_length_filter("one two three", "एक", cfg)  # ratio 3.0
        assert not passes_length_filter("one two three four", "एक", cfg)  # ratio 4.0
        assert not passes_length_filter("one", "एक दो तीन चार", cfg)  # ratio 4.0


class TestPreprocessSamanantar:
    """Tests for deduplication, contamination removal, sampling, and manifests."""

    def test_dedup_preserves_first_seen_order(self, tmp_path: Path) -> None:
        raw_path = tmp_path / "raw.jsonl"
        out_dir = tmp_path / "out"
        _write_jsonl(
            raw_path,
            [
                {"src": "First sentence here", "tgt": "पहला \u0928\u093c वाक्य"},
                {"src": "Second sentence here", "tgt": "दूसरा वाक्य"},
                # Duplicate after NFC + whitespace normalization
                {"src": "  First   sentence\nhere ", "tgt": "पहला \u0929 वाक्य"},
                {"src": "Third sentence here", "tgt": "तीसरा वाक्य"},
            ],
        )

        cfg = DataConfig(sample_size=10, seed=42)
        manifest = preprocess_samanantar(
            raw_path, out_dir, "hi", cfg, allow_fewer=True
        )

        assert manifest["raw_count"] == 4
        assert manifest["after_norm_dedup"] == 3
        assert manifest["sampled_count"] == 3

        ds = ParallelTextDataset(out_dir / "train.jsonl")
        assert list(ds) == [
            ("First sentence here", "पहला \u0929 वाक्य"),
            ("Second sentence here", "दूसरा वाक्य"),
            ("Third sentence here", "तीसरा वाक्य"),
        ]

    def test_flores_contamination_detection_and_removal(self, tmp_path: Path) -> None:
        raw_path = tmp_path / "raw.jsonl"
        dev_path = tmp_path / "dev.jsonl"
        devtest_path = tmp_path / "devtest.jsonl"
        out_dir = tmp_path / "out"

        _write_jsonl(
            raw_path,
            [
                {"src": "Clean pair one", "tgt": "स्वच्छ वाक्य एक"},
                # Matches FLORES dev src (with extra whitespace)
                {"src": "  Dev   source  sentence ", "tgt": "अन्य अनुवाद"},
                # Matches FLORES devtest tgt (decomposed NFD vs NFC)
                {"src": "Different source text", "tgt": "विकास \u0928\u093c परीक्षण"},
                {"src": "Clean pair two", "tgt": "स्वच्छ वाक्य दो"},
            ],
        )
        _write_jsonl(
            dev_path,
            [{"src": "Dev source sentence", "tgt": "देव अनुवाद"}],
        )
        _write_jsonl(
            devtest_path,
            [{"src": "Devtest source sentence", "tgt": "विकास \u0929 परीक्षण"}],
        )

        cfg = DataConfig(sample_size=10, seed=42)
        manifest = preprocess_samanantar(
            raw_path,
            out_dir,
            "hi",
            cfg,
            flores_dev_path=dev_path,
            flores_devtest_path=devtest_path,
            allow_fewer=True,
        )

        assert manifest["raw_count"] == 4
        assert manifest["after_length_filter"] == 4
        assert manifest["contamination_removed"] == 2
        assert manifest["sampled_count"] == 2

        ds = ParallelTextDataset(out_dir / "train.jsonl")
        assert list(ds) == [
            ("Clean pair one", "स्वच्छ वाक्य एक"),
            ("Clean pair two", "स्वच्छ वाक्य दो"),
        ]

    def test_seed_42_reproducibility(self, tmp_path: Path) -> None:
        raw_path = tmp_path / "raw.jsonl"
        records = [
            {"src": f"Source sentence number {i}", "tgt": f"लक्ष्य वाक्य संख्या {i}"}
            for i in range(100)
        ]
        _write_jsonl(raw_path, records)

        cfg = DataConfig(sample_size=25, seed=42)
        out1 = tmp_path / "out1"
        out2 = tmp_path / "out2"
        out3 = tmp_path / "out3"

        m1 = preprocess_samanantar(raw_path, out1, "hi", cfg)
        m2 = preprocess_samanantar(raw_path, out2, "hi", cfg)
        m3 = preprocess_samanantar(raw_path, out3, "hi", DataConfig(sample_size=25, seed=99))

        assert (out1 / "train.jsonl").read_text(encoding="utf-8") == (
            out2 / "train.jsonl"
        ).read_text(encoding="utf-8")
        assert m1 == m2
        assert (out1 / "train.jsonl").read_text(encoding="utf-8") != (
            out3 / "train.jsonl"
        ).read_text(encoding="utf-8")

    def test_pool_smaller_than_sample_size_raises(self, tmp_path: Path) -> None:
        raw_path = tmp_path / "raw.jsonl"
        _write_jsonl(raw_path, [{"src": "Hello world", "tgt": "नमस्ते दुनिया"}])

        cfg = DataConfig(sample_size=20_000, seed=42)
        with pytest.raises(ValueError, match="smaller than requested sample_size"):
            preprocess_samanantar(raw_path, tmp_path / "out", "hi", cfg)

    def test_pilot_20k_and_full_100k_configs(self, tmp_path: Path) -> None:
        pilot_cfg = load_config("configs/pilot.yaml")
        full_cfg = load_config("configs/full.yaml")
        assert pilot_cfg.data.sample_size == 20_000
        assert full_cfg.data.sample_size == 100_000
        assert pilot_cfg.data.seed == 42
        assert full_cfg.data.seed == 42

        # Verify 20,000 sampling end-to-end
        raw_path = tmp_path / "raw_20k.jsonl"
        records = [
            {"src": f"English sentence {i}", "tgt": f"தமிழ் வாக்கியம் {i}"}
            for i in range(20_050)
        ]
        _write_jsonl(raw_path, records)

        out_dir = tmp_path / "pilot_ta"
        manifest = preprocess_samanantar(raw_path, out_dir, "ta", pilot_cfg.data)
        assert manifest["sampled_count"] == 20_000
        assert manifest["stats"]["src"]["char"]["max"] > 0
        assert manifest["stats"]["tgt"]["word"]["p50"] > 0

        saved_manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert saved_manifest == manifest


class TestDatasetAndFloresLoader:
    """Tests for ParallelTextDataset and load_flores_split."""

    def test_parallel_text_dataset_and_dataloader(self, tmp_path: Path) -> None:
        jsonl_path = tmp_path / "train.jsonl"
        _write_jsonl(
            jsonl_path,
            [
                {"src": "Good morning", "tgt": "সুপ্রভাত"},
                {"src": "How are you", "tgt": "কেমন আছেন"},
                {"src": "Thank you very much", "tgt": "অনেক ধন্যবাদ"},
            ],
        )

        ds = ParallelTextDataset(jsonl_path)
        assert len(ds) == 3
        assert ds[0] == ("Good morning", "সুপ্রভাত")
        assert ds[2] == ("Thank you very much", "অনেক ধন্যবাদ")

        loader = DataLoader(ds, batch_size=2, shuffle=False)
        batches = list(loader)
        assert len(batches) == 2
        assert list(batches[0][0]) == ["Good morning", "How are you"]
        assert list(batches[0][1]) == ["সুপ্রভাত", "কেমন আছেন"]

    def test_load_flores_split_raw_layout(self, tmp_path: Path) -> None:
        dev_dir = tmp_path / "dev"
        dev_dir.mkdir(parents=True)
        (dev_dir / "eng_Latn.dev").write_text(
            "  Hello   world \nSecond line\n", encoding="utf-8"
        )
        (dev_dir / "ben_Beng.dev").write_text(
            "ওহে \u09ac\u09c7\u09be বিশ্ব\nদ্বিতীয় লাইন\n", encoding="utf-8"
        )

        items = load_flores_split(tmp_path, "dev", "bn")
        assert items == [
            {"src": "Hello world", "tgt": "ওহে \u09ac\u09cb বিশ্ব"},
            {"src": "Second line", "tgt": "দ্বিতীয় লাইন"},
        ]

    def test_load_flores_split_jsonl_layout(self, tmp_path: Path) -> None:
        _write_jsonl(
            tmp_path / "ta" / "devtest.jsonl",
            [{"src": "Test\tsentence", "tgt": "\u0b92\u0bd7 சோதனை"}],
        )

        items = load_flores_split(tmp_path, "devtest", "ta")
        assert items == [{"src": "Test sentence", "tgt": "\u0b94 சோதனை"}]
