"""ChromaDB persistent vector store wrapper."""
from __future__ import annotations

from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.core.config import get_settings
from backend.core.embeddings import BaseEmbedder, get_embedder
from backend.core.logger import get_logger

log = get_logger(__name__)


class VectorStore:
    """Persistent ChromaDB collection that uses an injected embedder."""

    def __init__(self, embedder: BaseEmbedder | None = None) -> None:
        s = get_settings()
        self.embedder = embedder or get_embedder()
        self._client = chromadb.PersistentClient(
            path=s.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        self._collection = self._client.get_or_create_collection(
            name=s.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
        log.info(
            "Vector store ready: collection=%s, count=%d",
            s.chroma_collection,
            self._collection.count(),
        )

    # ---------- write ----------
    def add(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not documents:
            return
        embeddings = self.embedder.embed(documents)
        self._collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        log.info("Indexed %d chunks", len(documents))

    # ---------- read ----------
    def query(self, text: str, top_k: int = 4) -> list[dict]:
        query_vec = self.embedder.embed([text])[0]
        result = self._collection.query(
            query_embeddings=[query_vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        return _flatten_chroma_result(result)

    # ---------- ops ----------
    def count(self) -> int:
        return int(self._collection.count())

    def reset(self) -> None:
        s = get_settings()
        try:
            self._client.delete_collection(s.chroma_collection)
        except Exception:  # noqa: BLE001
            pass
        self._collection = self._client.get_or_create_collection(
            name=s.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
        log.warning("Vector store reset.")


def _flatten_chroma_result(result: dict) -> list[dict]:
    """Convert chroma's list-of-lists response into per-hit dicts."""
    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    dists = (result.get("distances") or [[]])[0]
    ids = (result.get("ids") or [[]])[0]

    hits: list[dict] = []
    for i, doc in enumerate(docs):
        hits.append(
            {
                "id": ids[i] if i < len(ids) else None,
                "text": doc,
                "metadata": metas[i] if i < len(metas) else {},
                "distance": float(dists[i]) if i < len(dists) else None,
            }
        )
    return hits
