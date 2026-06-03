"""Pydantic request/response schemas."""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


# ---------- shared ----------
class SourceCitation(BaseModel):
    source: str
    chunk_index: int
    distance: Optional[float] = None
    snippet: str


# ---------- /upload ----------
class UploadResponse(BaseModel):
    document_id: str
    filename: str
    size_bytes: int
    saved_path: str
    num_chunks: int
    message: str = "Uploaded and indexed."


# ---------- /ingest ----------
class IngestRequest(BaseModel):
    directory: Optional[str] = Field(
        default=None,
        description="Directory to scan. Defaults to UPLOAD_DIR.",
    )
    reset: bool = Field(default=False, description="Wipe vector store first.")


class IngestResponse(BaseModel):
    files_processed: int
    chunks_indexed: int
    vector_count: int


# ---------- /query ----------
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    conversation_id: Optional[str] = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    stream: bool = Field(default=False)
    self_healing: bool = Field(default=True, description="Enable self-healing retrieval.")


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceCitation]
    conversation_id: str
    # Self-healing metadata
    confidence: str = "UNKNOWN"           # HIGH / MEDIUM / LOW / FAILED
    grounded: bool = True
    healing_triggered: bool = False
    rewrites_tried: list[str] = []
    best_score: float = 0.0
    attempts: int = 1
    issues: list[str] = []


# ---------- /health ----------
class HealthResponse(BaseModel):
    status: str = "ok"
    llm_provider: str
    embedding_provider: str
    vector_count: int
    details: dict[str, Any] = {}
