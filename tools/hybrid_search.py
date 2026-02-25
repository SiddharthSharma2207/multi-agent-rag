"""Hybrid search tool — dense vector + BM25 keyword search with RRF fusion.

Queries Qdrant using both semantic (vector) similarity and full-text
keyword matching, then fuses the two result lists using Reciprocal Rank
Fusion to produce a single ranked output.
"""

from __future__ import annotations

import logging
from typing import Any

from qdrant_client import QdrantClient, models as qmodels

from config.settings import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#  Module-level singletons (lazy-initialised)
# ---------------------------------------------------------------------------

_client: QdrantClient | None = None
_encoder: Any | None = None


def _get_client() -> QdrantClient:
    """Return (and lazily create) the Qdrant client singleton."""
    global _client
    if _client is None:
        settings = get_settings()
        _client = QdrantClient(url=settings.qdrant_url, prefer_grpc=False)
        logger.info("QdrantClient connected to %s", settings.qdrant_url)
    return _client


def _get_encoder():
    """Return (and lazily load) the fastembed encoder singleton."""
    global _encoder
    if _encoder is None:
        from fastembed import TextEmbedding

        settings = get_settings()
        _encoder = TextEmbedding(model_name=settings.embedding_model_name)
        logger.info("Fastembed model '%s' loaded", settings.embedding_model_name)
    return _encoder


def _encode_query(query: str) -> list[float]:
    """Encode a single query string into an embedding vector."""
    encoder = _get_encoder()
    embeddings = list(encoder.embed([query]))
    return embeddings[0].tolist()


# ---------------------------------------------------------------------------
#  RRF fusion
# ---------------------------------------------------------------------------

def _reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    k: int = 60,
) -> list[dict]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion.

    RRF score for a document ``d`` across ``N`` lists:
        RRF(d) = Σ  1 / (k + rank_i(d))

    Args:
        ranked_lists: Two or more lists of result dicts, each already
            sorted by relevance (best first).  Each dict **must** have
            a ``"point_id"`` key for deduplication.
        k: Smoothing constant (default 60, from the original RRF paper).

    Returns:
        Merged list sorted by descending RRF score.
    """
    rrf_scores: dict[str, float] = {}
    doc_map: dict[str, dict] = {}

    for result_list in ranked_lists:
        for rank, doc in enumerate(result_list, start=1):
            pid = str(doc["point_id"])
            rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (k + rank)
            # Keep the richer version (first occurrence wins).
            if pid not in doc_map:
                doc_map[pid] = doc

    # Sort by RRF score descending.
    sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)  # type: ignore[arg-type]
    fused: list[dict] = []
    for pid in sorted_ids:
        entry = dict(doc_map[pid])
        entry["rrf_score"] = round(rrf_scores[pid], 6)
        fused.append(entry)
    return fused


# ---------------------------------------------------------------------------
#  Dense (vector) search
# ---------------------------------------------------------------------------

def _dense_search(query: str, top_k: int) -> list[dict]:
    """Semantic search via dense embeddings."""
    client = _get_client()
    settings = get_settings()
    vector = _encode_query(query)

    try:
        hits = client.query_points(
            collection_name=settings.qdrant_collection,
            query=vector,
            limit=top_k,
            with_payload=True,
        ).points
    except Exception:
        logger.exception("Dense search failed")
        return []

    results: list[dict] = []
    for hit in hits:
        payload = hit.payload or {}
        results.append({
            "point_id": str(hit.id),
            "text": payload.get("text", ""),
            "score": hit.score,
            "metadata": {
                "source_file": payload.get("source_file", ""),
                "page_number": payload.get("page_number", 0),
                "chunk_index": payload.get("chunk_index", 0),
                "heading": payload.get("heading"),
            },
        })
    logger.debug("Dense search returned %d hits", len(results))
    return results


# ---------------------------------------------------------------------------
#  BM25 (keyword) search via full-text filter
# ---------------------------------------------------------------------------

def _keyword_search(query: str, top_k: int) -> list[dict]:
    """Keyword search using Qdrant's full-text index on the ``text`` field."""
    client = _get_client()
    settings = get_settings()

    try:
        hits, _offset = client.scroll(
            collection_name=settings.qdrant_collection,
            scroll_filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="text",
                        match=qmodels.MatchText(text=query),
                    )
                ]
            ),
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
    except Exception:
        logger.exception("Keyword search failed")
        return []

    results: list[dict] = []
    for hit in hits:
        payload = hit.payload or {}
        results.append({
            "point_id": str(hit.id),
            "text": payload.get("text", ""),
            "score": 1.0,  # scroll does not return relevance scores
            "metadata": {
                "source_file": payload.get("source_file", ""),
                "page_number": payload.get("page_number", 0),
                "chunk_index": payload.get("chunk_index", 0),
                "heading": payload.get("heading"),
            },
        })
    logger.debug("Keyword search returned %d hits", len(results))
    return results


# ---------------------------------------------------------------------------
#  Public tool function
# ---------------------------------------------------------------------------

def hybrid_search(query: str, top_k: int = 20) -> list[dict]:
    """Perform hybrid search (dense + BM25) with Reciprocal Rank Fusion.

    Combines semantic vector search with keyword full-text search in
    Qdrant, fuses the results using RRF, and returns the top-k results.

    Args:
        query: The natural language search query.
        top_k: Number of final results to return after fusion.

    Returns:
        List of dicts, each containing ``text``, ``metadata``, and
        ``rrf_score``, sorted by descending relevance.
    """
    logger.info("Hybrid search: query=%r, top_k=%d", query, top_k)

    dense_results = _dense_search(query, top_k=top_k)
    keyword_results = _keyword_search(query, top_k=top_k)

    if not dense_results and not keyword_results:
        logger.warning("Both dense and keyword search returned zero results")
        return []

    fused = _reciprocal_rank_fusion([dense_results, keyword_results], k=60)
    final = fused[:top_k]

    logger.info(
        "Hybrid search complete: dense=%d, keyword=%d, fused=%d, returned=%d",
        len(dense_results),
        len(keyword_results),
        len(fused),
        len(final),
    )
    return final
