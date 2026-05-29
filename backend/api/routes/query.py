"""Query / RAG route. Supports JSON response and streaming."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from backend.core.logger import get_logger
from backend.models.schemas import QueryRequest, QueryResponse
from backend.services.rag_service import RAGService

log = get_logger(__name__)
router = APIRouter()

_rag: RAGService | None = None


def _service() -> RAGService:
    global _rag
    if _rag is None:
        _rag = RAGService()
    return _rag


@router.post("/query", tags=["rag"])
def query(req: QueryRequest):
    """RAG question answering.

    If `stream=true`, returns a `text/event-stream`-style chunked text response
    ending with a final JSON line containing `conversation_id` and `sources`.
    Otherwise returns a JSON `QueryResponse`.
    """
    try:
        svc = _service()
        if req.stream:
            generator = svc.stream_answer(
                question=req.question,
                top_k=req.top_k,
                temperature=req.temperature,
                conversation_id=req.conversation_id,
            )
            return StreamingResponse(generator, media_type="text/plain")

        answer, sources, cid = svc.answer(
            question=req.question,
            top_k=req.top_k,
            temperature=req.temperature,
            conversation_id=req.conversation_id,
        )
        return QueryResponse(answer=answer, sources=sources, conversation_id=cid)
    except Exception as e:  # noqa: BLE001
        log.exception("Query failed")
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR, f"Query failed: {e}"
        ) from e
