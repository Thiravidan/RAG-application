"""Tests for the RAG service with a mocked LLM."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import pytest


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "vdb"))
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "rag.db"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("LOG_FILE", str(tmp_path / "app.log"))
    monkeypatch.setenv("EMBEDDING_PROVIDER", "sentence-transformers")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    from backend.core import config
    config.get_settings.cache_clear()  # type: ignore[attr-defined]
    yield
    config.get_settings.cache_clear()  # type: ignore[attr-defined]


class FakeLLM:
    """Deterministic stand-in for Groq/OpenAI clients."""

    def __init__(self, reply: str = "Paris [1]"):
        self.reply = reply
        self.last_messages: list[dict] | None = None

    def chat(self, messages, temperature: float = 0.2) -> str:
        self.last_messages = messages
        return self.reply

    def stream(self, messages, temperature: float = 0.2) -> Iterator[str]:
        self.last_messages = messages
        for token in self.reply.split():
            yield token + " "


def _seed_corpus():
    from backend.services.ingestion import IngestionService

    raw = Path(os.environ["UPLOAD_DIR"])
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "geo.txt").write_text(
        "Paris is the capital of France.\nFrance is in Europe.",
        encoding="utf-8",
    )
    IngestionService().ingest_directory()


def test_rag_answer_with_sources():
    from backend.services.rag_service import RAGService

    _seed_corpus()
    rag = RAGService(llm=FakeLLM("Paris is the capital of France [1]."))
    answer, sources, cid = rag.answer("What is the capital of France?", top_k=3)
    assert "Paris" in answer
    assert len(sources) > 0
    assert sources[0].source == "geo.txt"
    assert cid  # conversation persisted


def test_rag_stream_yields_tokens_and_final_meta():
    from backend.services.rag_service import RAGService

    _seed_corpus()
    rag = RAGService(llm=FakeLLM("Paris is the capital."))
    pieces = list(rag.stream_answer("Capital of France?", top_k=2))
    # All but last are text tokens; last is the JSON envelope (string).
    assert len(pieces) >= 2
    assert "__final__" in pieces[-1]


def test_rag_conversation_history_is_used():
    from backend.core.database import Database
    from backend.services.rag_service import RAGService

    _seed_corpus()
    db = Database()
    cid = db.create_conversation()
    db.add_message(cid, "user", "Hi")
    db.add_message(cid, "assistant", "Hello!")

    llm = FakeLLM("Answer")
    rag = RAGService(llm=llm, db=db)
    rag.answer("Where is Paris?", conversation_id=cid)

    roles = [m["role"] for m in llm.last_messages or []]
    assert "system" in roles
    # history was injected
    assert roles.count("user") >= 2
