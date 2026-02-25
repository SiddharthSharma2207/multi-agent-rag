"""Document listing tool — enumerate available corpus files.

Queries Qdrant to discover distinct ``source_file`` values across all
stored chunks and returns summary metadata for each document.
"""

from __future__ import annotations

import logging
from collections import defaultdict

from qdrant_client import QdrantClient

from config.settings import get_settings

logger = logging.getLogger(__name__)

_client: QdrantClient | None = None


def _get_client() -> QdrantClient:
    """Return (and lazily create) the Qdrant client singleton."""
    global _client
    if _client is None:
        settings = get_settings()
        _client = QdrantClient(url=settings.qdrant_url, prefer_grpc=False)
        logger.info("QdrantClient connected to %s", settings.qdrant_url)
    return _client


def list_documents() -> list[dict]:
    """List all documents in the corpus with summary metadata.

    Scrolls through every point in the Qdrant collection and aggregates
    per-file statistics.

    Returns:
        List of dicts, each containing:
        - ``source_file``: the original filename
        - ``chunk_count``: number of chunks from this file
        - ``page_range``: ``[min_page, max_page]``
    """
    client = _get_client()
    settings = get_settings()

    logger.info("Listing documents in collection '%s'", settings.qdrant_collection)

    file_stats: dict[str, dict] = defaultdict(
        lambda: {"chunk_count": 0, "min_page": float("inf"), "max_page": 0}
    )

    offset = None
    batch_size = 100

    try:
        while True:
            points, next_offset = client.scroll(
                collection_name=settings.qdrant_collection,
                limit=batch_size,
                offset=offset,
                with_payload=["source_file", "page_number"],
                with_vectors=False,
            )

            if not points:
                break

            for point in points:
                payload = point.payload or {}
                source = payload.get("source_file", "unknown")
                page = payload.get("page_number", 0)
                stats = file_stats[source]
                stats["chunk_count"] += 1
                stats["min_page"] = min(stats["min_page"], page)
                stats["max_page"] = max(stats["max_page"], page)

            offset = next_offset
            if offset is None:
                break

    except Exception:
        logger.exception("Failed to list documents from Qdrant")
        return []

    results = [
        {
            "source_file": filename,
            "chunk_count": stats["chunk_count"],
            "page_range": [
                int(stats["min_page"]) if stats["min_page"] != float("inf") else 0,
                int(stats["max_page"]),
            ],
        }
        for filename, stats in sorted(file_stats.items())
    ]

    logger.info("Found %d documents in corpus", len(results))
    return results
