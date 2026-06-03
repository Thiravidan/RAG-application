"""Query / RAG route. Uses Self-Healing RAG by default."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from backend.core.logger import get_logger
from backend.models.schemas import QueryRequest, QueryResponse
from backend.services.rag_service import RAGService
from backend.services.self_healing_rag import SelfHealingRAGService

log = get_logger(__name__)
router = APIRouter()

_healing_svc: SelfHealingRAGService | None = None
_plain_svc: RAGService | None = None


def _get_healing() -> SelfHealingRAGService:
    global _healing_svc
    if _healing_svc is None:
        _healing_svc = SelfHealingRAGService()
    return _healing_svc


def _get_plain() -> RAGService:
    global _plain_svc
    if _plain_svc is None:
        _plain_svc = RAGService()
    return _plain_svc


@router.post("/query", tags=["rag"])
def query(req: QueryRequest):
    """RAG question answering with optional self-healing.

    Set `self_healing=false` to use the classic RAG pipeline.
    If `stream=true`, returns chunked text ending with a JSON envelope
    containing confidence + sources metadata.
    """
    try:
        if req.self_healing:
            svc = _get_healing()
            if req.stream:
                return StreamingResponse(
                    svc.stream_answer(
                        question=req.question,
                        top_k=req.top_k,
                        temperature=req.temperature,
                        conversation_id=req.conversation_id,
                    ),
                    media_type="text/plain",
                )
            result = svc.answer(
                question=req.question,
                top_k=req.top_k,
                temperature=req.temperature,
                conversation_id=req.conversation_id,
            )
            return QueryResponse(
                answer=result.answer,
                sources=result.sources,
                conversation_id=result.conversation_id,
                confidence=result.confidence,
                grounded=result.grounded,
                healing_triggered=result.healing_triggered,
                rewrites_tried=result.rewrites_tried,
                best_score=result.best_score,
                attempts=result.attempts,
                issues=result.issues,
            )
        else:
            # Plain RAG (no healing)
            svc_plain = _get_plain()
            if req.stream:
                return StreamingResponse(
                    svc_plain.stream_answer(
                        question=req.question,
                        top_k=req.top_k,
                        temperature=req.temperature,
                        conversation_id=req.conversation_id,
                    ),
                    media_type="text/plain",
                )
            answer, sources, cid = svc_plain.answer(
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
