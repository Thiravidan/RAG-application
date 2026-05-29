"""Health route."""
from __future__ import annotations

from fastapi import APIRouter

from backend.core.config import get_settings
from backend.core.vectorstore import VectorStore
from backend.models.schemas import HealthResponse

router = APIRouter()

_store: VectorStore | None = None


def _get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    s = get_settings()
    count = 0
    details: dict = {}
    try:
        count = _get_store().count()
    except Exception as e:  # noqa: BLE001
        details["vectorstore_error"] = str(e)
    return HealthResponse(
        status="ok",
        llm_provider=s.llm_provider,
        embedding_provider=s.embedding_provider,
        vector_count=count,
        details={"chroma_collection": s.chroma_collection, **details},
    )
