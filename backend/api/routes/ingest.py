"""Bulk-ingest from a directory."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, status

from backend.core.logger import get_logger
from backend.models.schemas import IngestRequest, IngestResponse
from backend.services.ingestion import IngestionService

log = get_logger(__name__)
router = APIRouter()


@router.post("/ingest", response_model=IngestResponse, tags=["ingestion"])
def ingest(req: IngestRequest) -> IngestResponse:
    try:
        service = IngestionService()
        directory = Path(req.directory) if req.directory else None
        result = service.ingest_directory(directory=directory, reset=req.reset)
        return IngestResponse(**result)
    except Exception as e:  # noqa: BLE001
        log.exception("Bulk ingestion failed")
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR, f"Ingest failed: {e}"
        ) from e
