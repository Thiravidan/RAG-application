"""Retriever — semantic search wrapper around the vector store."""
from __future__ import annotations

from dataclasses import dataclass

from backend.core.config import get_settings
from backend.core.logger import get_logger
from backend.core.vectorstore import VectorStore

log = get_logger(__name__)


@dataclass
class RetrievedChunk:
    text: str
    source: str
    chunk_index: int
    distance: float | None
    metadata: dict

    def citation(self) -> str:
        return f"{self.source}#chunk-{self.chunk_index}"


class Retriever:
    """Semantic retriever returning typed chunks."""

    def __init__(self, store: VectorStore | None = None) -> None:
        self.store = store or VectorStore()
        self.default_k = get_settings().top_k

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        k = top_k or self.default_k
        raw_hits = self.store.query(query, top_k=k)
        chunks: list[RetrievedChunk] = []
        for h in raw_hits:
            meta = h.get("metadata") or {}
            chunks.append(
                RetrievedChunk(
                    text=h["text"],
                    source=str(meta.get("source", "unknown")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    distance=h.get("distance"),
                    metadata=meta,
                )
            )
        log.info("Retrieved %d chunks for query (len=%d)", len(chunks), len(query))
        return chunks
