"""FastAPI application entrypoint."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import health, ingest, query, retrieve, upload
from backend.core.config import get_settings
from backend.core.logger import get_logger

log = get_logger(__name__)
settings = get_settings()

app = FastAPI(
    title="RAG Application API",
    version="1.0.0",
    description="Retrieval-Augmented Generation backend (Groq + Chroma).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(upload.router)
app.include_router(ingest.router)
app.include_router(query.router)
app.include_router(retrieve.router)


@app.on_event("startup")
def _startup() -> None:
    log.info(
        "API started. provider=%s embeddings=%s collection=%s",
        settings.llm_provider,
        settings.embedding_provider,
        settings.chroma_collection,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
