"""Citation formatting tool — convert chunk metadata into readable strings.

Produces human-readable citation references from the metadata attached
to each retrieved chunk.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def format_citations(chunks: list[dict]) -> list[str]:
    """Convert a list of chunk dicts into formatted citation strings.

    Each chunk dict is expected to have a ``"metadata"`` key containing
    at minimum ``"source_file"`` and ``"page_number"``.  If a
    ``"heading"`` field is present, it is included in the citation.

    Args:
        chunks: List of chunk dicts (as returned by ``hybrid_search``
            or ``rerank``).

    Returns:
        List of formatted citation strings, one per chunk, e.g.
        ``"[Source: contract.pdf, Page 12, Section: TERMINATION]"``.
    """
    if not chunks:
        logger.warning("No chunks provided for citation formatting")
        return []

    citations: list[str] = []

    for idx, chunk in enumerate(chunks):
        metadata = chunk.get("metadata", {})
        source_file = metadata.get("source_file", "Unknown")
        page_number = metadata.get("page_number", "?")

        parts = [f"Source: {source_file}", f"Page {page_number}"]

        heading = metadata.get("heading")
        if heading:
            parts.append(f"Section: {heading}")

        citation = "[" + ", ".join(parts) + "]"
        citations.append(citation)

        logger.debug("Citation %d: %s", idx + 1, citation)

    logger.info("Formatted %d citations", len(citations))
    return citations
