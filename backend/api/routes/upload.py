"""File upload + index route."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from backend.core.config import get_settings
from backend.core.logger import get_logger
from backend.models.schemas import UploadResponse
from backend.services.ingestion import SUPPORTED_EXTS, IngestionService

log = get_logger(__name__)
router = APIRouter()


@router.post("/upload", response_model=UploadResponse, tags=["ingestion"])
async def upload(file: UploadFile = File(...)) -> UploadResponse:
    s = get_settings()
    if not file.filename:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Empty filename.")

    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Unsupported file type {ext}. Allowed: {sorted(SUPPORTED_EXTS)}",
        )

    upload_dir = Path(s.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / Path(file.filename).name

    data = await file.read()
    max_bytes = s.max_upload_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"File too large (>{s.max_upload_mb} MB).",
        )
    dest.write_bytes(data)

    try:
        service = IngestionService()
        doc_id, n_chunks = service.ingest_file(dest)
    except Exception as e:  # noqa: BLE001
        log.exception("Ingestion failed for %s", dest.name)
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR, f"Ingestion failed: {e}"
        ) from e

    return UploadResponse(
        document_id=doc_id,
        filename=dest.name,
        size_bytes=len(data),
        saved_path=str(dest),
        num_chunks=n_chunks,
    )
