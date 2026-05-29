"""Embedding providers. Default = local SentenceTransformer (no API key needed)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from backend.core.config import get_settings
from backend.core.logger import get_logger

log = get_logger(__name__)


class BaseEmbedder(ABC):
    """Contract for embedding backends."""

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]: ...

    @property
    @abstractmethod
    def dimension(self) -> int: ...


class SentenceTransformerEmbedder(BaseEmbedder):
    """Local embeddings via sentence-transformers."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # local import (heavy)

        log.info("Loading SentenceTransformer model: %s", model_name)
        self._model = SentenceTransformer(model_name)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            texts, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True
        )
        return vectors.tolist()

    @property
    def dimension(self) -> int:
        return self._dim


class OpenAIEmbedder(BaseEmbedder):
    """Embeddings via OpenAI API."""

    def __init__(self, model_name: str, api_key: str) -> None:
        from openai import OpenAI

        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI embeddings.")
        self._client = OpenAI(api_key=api_key)
        self._model = model_name
        # text-embedding-3-small => 1536, -3-large => 3072. Detect lazily.
        self._dim: int | None = None

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        resp = self._client.embeddings.create(model=self._model, input=texts)
        vectors = [d.embedding for d in resp.data]
        if self._dim is None and vectors:
            self._dim = len(vectors[0])
        return vectors

    @property
    def dimension(self) -> int:
        if self._dim is None:
            # Probe with a tiny input.
            self.embed(["dimension-probe"])
        return int(self._dim or 0)


def get_embedder() -> BaseEmbedder:
    """Factory. Picks backend from settings."""
    s = get_settings()
    if s.embedding_provider == "openai":
        return OpenAIEmbedder(s.openai_embedding_model, s.openai_api_key)
    return SentenceTransformerEmbedder(s.embedding_model)
