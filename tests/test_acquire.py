"""Unit tests for dataset acquisition (`src.data.acquire`)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tarfile
from typing import Any

import pytest

from src.data.acquire import (
    FLORES_EXPECTED_COUNTS,
    FLORES_LICENSE,
    SAMANANTAR_DATASET_ID,
    SAMANANTAR_LICENSE,
    acquire_flores200,
    acquire_samanantar,
    verify_flores_integrity,
)
from src.utils.config import LANGUAGE_METADATA


class _FakeStream:
    """Minimal HuggingFace-like streaming dataset with `.skip()` and `.info`."""

    def __init__(self, rows: list[dict[str, Any]], version: str = "abc123sha") -> None:
        self._rows = rows
        self.info = type("Info", (), {"version": version})()
        self.skip_called_with: int | None = None

    def skip(self, n: int) -> "_FakeStream":
        self.skip_called_with = n
        return _FakeStream(self._rows[n:], version=self.info.version)

    def __iter__(self):
        return iter(self._rows)


def _build_flores_tar_bytes(
    dev_count: int = 997,
    devtest_count: int = 1012,
    languages: tuple[str, ...] = ("hi", "ta", "bn"),
) -> bytes:
    """Create an in-memory FLORES-200 `.tar.gz` archive."""
    buf = io.BytesIO()
    counts = {"dev": dev_count, "devtest": devtest_count}
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for split, count in counts.items():
            eng_lines = [f"English {split} sentence {i}" for i in range(count)]
            _add_text_member(
                tar,
                f"flores200_dataset/{split}/eng_Latn.{split}",
                "\n".join(eng_lines) + "\n",
            )
            for lang in languages:
                flores_code = LANGUAGE_METADATA[lang]["flores_code"]
                tgt_lines = [f"{lang} {split} sentence {i}" for i in range(count)]
                _add_text_member(
                    tar,
                    f"flores200_dataset/{split}/{flores_code}.{split}",
                    "\n".join(tgt_lines) + "\n",
                )
    return buf.getvalue()


def _add_text_member(tar: tarfile.TarFile, name: str, content: str) -> None:
    data = content.encode("utf-8")
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


class _FakeHTTPResponse:
    def __init__(self, payload: bytes, status: int) -> None:
        self._stream = io.BytesIO(payload)
        self.status = status

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def getcode(self) -> int:
        return self.status

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def test_acquire_samanantar_writes_jsonl_and_provenance(tmp_path: Path) -> None:
    # Include NFD Hindi character (\u0928\u093c -> \u0929) to verify NFC normalization.
    nfd_hindi = "\u0928\u093c"
    rows = [
        {"src": f"Hello {i}", "tgt": f"{nfd_hindi} {i}"}
        for i in range(5)
    ]
    fake_stream = _FakeStream(rows, version="sha-rev-001")

    def fake_loader(*args, **kwargs):
        return fake_stream

    out_path = acquire_samanantar(
        lang="hi",
        output_dir=tmp_path,
        max_rows=3,
        revision="main",
        dataset_loader=fake_loader,
    )

    assert out_path == tmp_path / "hi.jsonl"
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    first = json.loads(lines[0])
    assert first["id"] == 0
    assert first["src"] == "Hello 0"
    assert first["tgt"] == "\u0929 0"  # NFC normalized

    prov_path = tmp_path / "hi_provenance.json"
    assert prov_path.exists()
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    assert prov["dataset_id"] == SAMANANTAR_DATASET_ID
    assert prov["config"] == "hi"
    assert prov["language"] == "hi"
    assert prov["revision"] == "sha-rev-001"
    assert prov["requested_revision"] == "main"
    assert prov["license"] == SAMANANTAR_LICENSE
    assert prov["row_count"] == 3
    assert "timestamp" in prov


def test_acquire_samanantar_resumes_and_repairs_partial_file(tmp_path: Path) -> None:
    out_path = tmp_path / "ta.jsonl"
    # Pre-populate 2 valid lines + 1 truncated/corrupted trailing line.
    existing = (
        json.dumps({"id": 0, "src": "s0", "tgt": "t0"}) + "\n"
        + json.dumps({"id": 1, "src": "s1", "tgt": "t1"}) + "\n"
        + '{"id": 2, "src": "broken'
    )
    out_path.write_text(existing, encoding="utf-8")

    rows = [{"src": f"s{i}", "tgt": f"t{i}"} for i in range(6)]
    calls = 0

    def fake_loader(*args, **kwargs):
        nonlocal calls
        calls += 1
        return _FakeStream(rows)

    acquire_samanantar(
        lang="ta",
        output_dir=tmp_path,
        max_rows=4,
        dataset_loader=fake_loader,
    )

    assert calls == 1
    records = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 4
    assert [r["id"] for r in records] == [0, 1, 2, 3]
    assert records[2]["src"] == "s2"
    assert records[3]["tgt"] == "t3"

    # Subsequent call when already >= max_rows should not invoke loader.
    def fail_if_called(*args, **kwargs):
        raise AssertionError("dataset_loader should not be called when cached >= max_rows")

    acquire_samanantar(
        lang="ta",
        output_dir=tmp_path,
        max_rows=4,
        dataset_loader=fail_if_called,
    )


def test_acquire_samanantar_rejects_unknown_language(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported language"):
        acquire_samanantar("fr", tmp_path)


def test_acquire_flores200_resumable_download_and_integrity(tmp_path: Path) -> None:
    tar_bytes = _build_flores_tar_bytes(dev_count=997, devtest_count=1012)
    split_offset = len(tar_bytes) // 3

    # Simulate an interrupted previous download.
    part_path = tmp_path / "flores200_dataset.tar.gz.part"
    part_path.write_bytes(tar_bytes[:split_offset])

    seen_headers: list[dict[str, str]] = []

    def fake_urlopen(req, timeout=60):
        headers = {k.lower(): v for k, v in req.header_items()}
        seen_headers.append(headers)
        assert headers.get("range") == f"bytes={split_offset}-"
        return _FakeHTTPResponse(tar_bytes[split_offset:], status=206)

    flores_dir = acquire_flores200(
        output_dir=tmp_path,
        url="https://example.com/flores200_dataset.tar.gz",
        languages=("hi", "ta", "bn"),
        urlopen_fn=fake_urlopen,
    )

    assert flores_dir == tmp_path
    assert len(seen_headers) == 1
    assert (tmp_path / "flores200_dataset.tar.gz").exists()
    assert not part_path.exists()

    # Check extracted files and provenance.
    for split, expected in FLORES_EXPECTED_COUNTS.items():
        for lang in ("hi", "ta", "bn"):
            jsonl_path = tmp_path / f"{split}_{lang}.jsonl"
            assert jsonl_path.exists()
            lines = jsonl_path.read_text(encoding="utf-8").splitlines()
            assert len(lines) == expected

    prov = json.loads((tmp_path / "provenance.json").read_text(encoding="utf-8"))
    assert prov["license"] == FLORES_LICENSE
    assert prov["splits"]["dev"]["expected_count"] == 997
    assert prov["splits"]["devtest"]["expected_count"] == 1012
    assert prov["splits"]["dev"]["actual_counts"] == {"hi": 997, "ta": 997, "bn": 997}

    summary = verify_flores_integrity(tmp_path, ("hi", "ta", "bn"))
    assert summary["status"] == "ok"
    assert summary["splits"] == {"dev": 997, "devtest": 1012}

    # Re-running acquire_flores200 should hit the verified cache without HTTP calls.
    def fail_urlopen(*args, **kwargs):
        raise AssertionError("urlopen should not be called when FLORES is already verified")

    acquire_flores200(
        output_dir=tmp_path,
        url="https://example.com/flores200_dataset.tar.gz",
        languages=("hi", "ta", "bn"),
        urlopen_fn=fail_urlopen,
    )


def test_acquire_flores200_raises_on_mismatched_archive_counts(tmp_path: Path) -> None:
    bad_tar = _build_flores_tar_bytes(dev_count=995, devtest_count=1012)

    def fake_urlopen(req, timeout=60):
        return _FakeHTTPResponse(bad_tar, status=200)

    with pytest.raises(ValueError, match="count mismatch: expected 997, got 995"):
        acquire_flores200(
            output_dir=tmp_path,
            url="https://example.com/flores200_dataset.tar.gz",
            languages=("hi", "ta", "bn"),
            urlopen_fn=fake_urlopen,
        )


def test_verify_flores_integrity_detects_count_and_alignment_errors(tmp_path: Path) -> None:
    tar_bytes = _build_flores_tar_bytes(dev_count=997, devtest_count=1012)

    def fake_urlopen(req, timeout=60):
        return _FakeHTTPResponse(tar_bytes, status=200)

    acquire_flores200(
        output_dir=tmp_path,
        url="https://example.com/flores200_dataset.tar.gz",
        languages=("hi", "ta", "bn"),
        urlopen_fn=fake_urlopen,
    )

    # 1. Corrupt alignment in dev_ta.jsonl (change first src sentence).
    ta_dev = tmp_path / "dev_ta.jsonl"
    ta_lines = ta_dev.read_text(encoding="utf-8").splitlines()
    first_rec = json.loads(ta_lines[0])
    first_rec["src"] = "Mismatched English sentence"
    ta_lines[0] = json.dumps(first_rec)
    ta_dev.write_text("\n".join(ta_lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="source sentences do not align"):
        verify_flores_integrity(tmp_path, ("hi", "ta", "bn"))

    # 2. Truncate devtest_hi.jsonl to trigger count mismatch.
    hi_devtest = tmp_path / "devtest_hi.jsonl"
    hi_lines = hi_devtest.read_text(encoding="utf-8").splitlines()
    hi_devtest.write_text("\n".join(hi_lines[:-2]) + "\n", encoding="utf-8")

    # Restore ta_dev so we specifically hit the devtest_hi count mismatch.
    ta_rec = json.loads(ta_lines[0])
    ta_rec["src"] = "English dev sentence 0"
    ta_lines[0] = json.dumps(ta_rec)
    ta_dev.write_text("\n".join(ta_lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="count mismatch: expected 1012, got 1010"):
        verify_flores_integrity(tmp_path, ("hi", "ta", "bn"))
