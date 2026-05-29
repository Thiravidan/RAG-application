"""CLI: bulk-ingest every supported file under data/raw (or a custom dir)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make 'backend' importable when run as a script.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.core.logger import get_logger  # noqa: E402
from backend.services.ingestion import IngestionService  # noqa: E402

log = get_logger("scripts.ingest")


def main() -> int:
    parser = argparse.ArgumentParser(description="Bulk-ingest documents into the RAG store.")
    parser.add_argument(
        "--dir", "-d", default=None,
        help="Directory to scan (defaults to UPLOAD_DIR from .env).",
    )
    parser.add_argument(
        "--reset", action="store_true",
        help="Wipe the vector collection before ingesting.",
    )
    args = parser.parse_args()

    svc = IngestionService()
    result = svc.ingest_directory(
        directory=Path(args.dir) if args.dir else None,
        reset=args.reset,
    )
    log.info("Done: %s", result)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
