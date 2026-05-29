"""Debug route — shows exactly which chunks would be retrieved for a query."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.core.retriever import Retriever

router = APIRouter()


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)


@router.post("/retrieve", tags=["debug"])
def retrieve(req: RetrieveRequest):
    """Returns the raw retrieved chunks with similarity scores — no LLM called."""
    retriever = Retriever()
    chunks = retriever.retrieve(req.query, top_k=req.top_k)
    return {
        "query": req.query,
        "top_k": req.top_k,
        "chunks_retrieved": len(chunks),
        "chunks": [
            {
                "rank": i + 1,
                "source": c.source,
                "chunk_index": c.chunk_index,
                "similarity_score": round(1 - (c.distance or 0), 4),   # 1=perfect, 0=unrelated
                "distance": round(c.distance or 0, 4),                  # 0=perfect, 2=opposite
                "text_preview": c.text[:300] + ("..." if len(c.text) > 300 else ""),
                "full_text": c.text,
            }
            for i, c in enumerate(chunks)
        ],
    }
