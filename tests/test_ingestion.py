"""Tests for ingestion: chunker + loader + service (uses a temp Chroma dir)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

# Isolate test data BEFORE importing app modules.
@pytest.fixture(autouse=True)
def _isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "vdb"))
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "rag.db"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("LOG_FILE", str(tmp_path / "app.log"))
    monkeypatch.setenv("EMBEDDING_PROVIDER", "sentence-transformers")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    # Force fresh settings cache
    from backend.core import config
    config.get_settings.cache_clear()  # type: ignore[attr-defined]
    yield
    config.get_settings.cache_clear()  # type: ignore[attr-defined]


def test_chunker_splits_long_text():
    from backend.services.ingestion import TextChunker

    chunker = TextChunker(chunk_size=100, overlap=20)
    text = ("Sentence one. " * 50).strip()
    chunks = chunker.split(text)
    assert len(chunks) > 1
    assert all(len(c) <= 130 for c in chunks)  # +slack for boundary trimming


def test_chunker_short_text_single_chunk():
    from backend.services.ingestion import TextChunker

    chunks = TextChunker(200, 20).split("hello world")
    assert chunks == ["hello world"]


def test_chunker_rejects_bad_overlap():
    from backend.services.ingestion import TextChunker

    with pytest.raises(ValueError):
        TextChunker(100, 100)


def test_loader_txt(tmp_path):
    from backend.services.ingestion import DocumentLoader

    f = tmp_path / "a.txt"
    f.write_text("hello there", encoding="utf-8")
    assert DocumentLoader.load(f) == "hello there"


def test_ingestion_service_indexes_txt(tmp_path):
    from backend.services.ingestion import IngestionService

    raw = Path(os.environ["UPLOAD_DIR"])
    raw.mkdir(parents=True, exist_ok=True)
    sample = raw / "doc.txt"
    sample.write_text(
        "Paris is the capital of France.\n\n"
        "The Eiffel Tower is located in Paris.\n\n"
        "France is in Western Europe.",
        encoding="utf-8",
    )

    svc = IngestionService()
    result = svc.ingest_directory()
    assert result["files_processed"] == 1
    assert result["chunks_indexed"] >= 1
    assert result["vector_count"] >= 1
