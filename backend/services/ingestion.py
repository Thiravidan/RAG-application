"""Document ingestion: load -> chunk -> embed -> index."""
from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Iterable

from backend.core.config import get_settings
from backend.core.database import Database
from backend.core.logger import get_logger
from backend.core.vectorstore import VectorStore

log = get_logger(__name__)

SUPPORTED_EXTS = {".txt", ".md", ".pdf", ".docx"}


# ====================================================================
# Loaders
# ====================================================================
class DocumentLoader:
    """Reads text from supported file types."""

    @staticmethod
    def load(path: Path) -> str:
        ext = path.suffix.lower()
        if ext in (".txt", ".md"):
            return path.read_text(encoding="utf-8", errors="ignore")
        if ext == ".pdf":
            return DocumentLoader._load_pdf(path)
        if ext == ".docx":
            return DocumentLoader._load_docx(path)
        raise ValueError(f"Unsupported file type: {ext}")

    @staticmethod
    def _load_pdf(path: Path) -> str:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        parts = []
        for page in reader.pages:
            try:
                parts.append(page.extract_text() or "")
            except Exception as e:  # noqa: BLE001
                log.warning("PDF page extract failed in %s: %s", path.name, e)
        return "\n\n".join(parts)

    @staticmethod
    def _load_docx(path: Path) -> str:
        import docx  # python-docx

        doc = docx.Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)


# ====================================================================
# Chunker
# ====================================================================
class TextChunker:
    """Character-based chunker with overlap. Splits on paragraphs first when possible."""

    def __init__(self, chunk_size: int, overlap: int) -> None:
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str) -> list[str]:
        text = re.sub(r"\r\n?", "\n", text).strip()
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        chunks: list[str] = []
        start = 0
        n = len(text)
        while start < n:
            end = min(start + self.chunk_size, n)
            # Try to break on a sentence/paragraph boundary near `end`.
            window = text[start:end]
            if end < n:
                break_at = max(
                    window.rfind("\n\n"),
                    window.rfind(". "),
                    window.rfind("\n"),
                )
                if break_at > self.chunk_size * 0.5:
                    end = start + break_at + 1
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= n:
                break
            start = max(end - self.overlap, start + 1)
        return chunks


# ====================================================================
# Ingestion service
# ====================================================================
class IngestionService:
    """Coordinates loading, chunking, embedding, and indexing."""

    def __init__(
        self,
        vectorstore: VectorStore | None = None,
        db: Database | None = None,
    ) -> None:
        s = get_settings()
        self.vectorstore = vectorstore or VectorStore()
        self.db = db or Database()
        self.chunker = TextChunker(s.chunk_size, s.chunk_overlap)
        self.upload_dir = Path(s.upload_dir)

    # ---------- single file ----------
    def ingest_file(self, path: Path) -> tuple[str, int]:
        """Returns (document_id, num_chunks)."""
        if not path.exists():
            raise FileNotFoundError(path)
        if path.suffix.lower() not in SUPPORTED_EXTS:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        log.info("Ingesting %s", path)
        text = DocumentLoader.load(path)
        chunks = self.chunker.split(text)
        if not chunks:
            log.warning("No text extracted from %s", path.name)
            doc_id = self.db.add_document(path.name, str(path), path.stat().st_size, 0)
            return doc_id, 0

        ids, docs, metas = [], [], []
        for idx, chunk in enumerate(chunks):
            ids.append(f"{path.stem}-{uuid.uuid4().hex[:8]}-{idx}")
            docs.append(chunk)
            metas.append(
                {
                    "source": path.name,
                    "path": str(path),
                    "chunk_index": idx,
                }
            )

        self.vectorstore.add(ids=ids, documents=docs, metadatas=metas)
        doc_id = self.db.add_document(
            path.name, str(path), path.stat().st_size, len(chunks)
        )
        return doc_id, len(chunks)

    # ---------- directory ----------
    def ingest_directory(
        self, directory: Path | None = None, reset: bool = False
    ) -> dict:
        directory = Path(directory) if directory else self.upload_dir
        if reset:
            self.vectorstore.reset()

        files = [p for p in _walk(directory) if p.suffix.lower() in SUPPORTED_EXTS]
        total_chunks = 0
        for f in files:
            try:
                _, n = self.ingest_file(f)
                total_chunks += n
            except Exception as e:  # noqa: BLE001
                log.exception("Failed to ingest %s: %s", f, e)

        return {
            "files_processed": len(files),
            "chunks_indexed": total_chunks,
            "vector_count": self.vectorstore.count(),
        }


def _walk(directory: Path) -> Iterable[Path]:
    if not directory.exists():
        return []
    return [p for p in directory.rglob("*") if p.is_file()]
