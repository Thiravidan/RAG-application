"""Application configuration loaded from environment variables (.env)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed settings. Reads `.env` automatically."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- LLM ----
    llm_provider: Literal["groq", "openai"] = Field(default="groq")
    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="llama-3.3-70b-versatile")
    openai_api_key: str = Field(default="")
    openai_model: str = Field(default="gpt-4o-mini")

    # ---- Embeddings ----
    embedding_provider: Literal["sentence-transformers", "openai"] = Field(
        default="sentence-transformers"
    )
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    openai_embedding_model: str = Field(default="text-embedding-3-small")

    # ---- Vector store ----
    chroma_persist_dir: str = Field(default="./vectordb")
    chroma_collection: str = Field(default="rag_documents")

    # ---- Chunking ----
    chunk_size: int = Field(default=800)
    chunk_overlap: int = Field(default=120)

    # ---- Retrieval ----
    top_k: int = Field(default=4)

    # ---- API ----
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_base_url: str = Field(default="http://localhost:8000")

    # ---- Storage ----
    sqlite_path: str = Field(default="./data/rag_app.db")
    upload_dir: str = Field(default="./data/raw")
    max_upload_mb: int = Field(default=25)

    # ---- Logging ----
    log_level: str = Field(default="INFO")
    log_file: str = Field(default="./data/app.log")

    def ensure_dirs(self) -> None:
        """Create runtime directories if missing."""
        for p in (self.chroma_persist_dir, self.upload_dir, Path(self.sqlite_path).parent):
            Path(p).mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
