"""Cross-encoder reranking tool.

Uses a ``sentence-transformers`` ``CrossEncoder`` to re-score and
re-sort a candidate list of documents against the original query.
The model is loaded lazily on first call.
"""

from __future__ import annotations

import logging

from config.settings import get_settings

logger = logging.getLogger(__name__)

# Module-level singleton for the cross-encoder model.
_cross_encoder = None


def _get_cross_encoder():
    """Return (and lazily load) the cross-encoder model."""
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder

        settings = get_settings()
        _cross_encoder = CrossEncoder(settings.reranker_model)
        logger.info("CrossEncoder '%s' loaded", settings.reranker_model)
    return _cross_encoder


def rerank(
    query: str,
    documents: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """Rerank a list of document dicts using a cross-encoder model.

    Each document dict is expected to have at least a ``"text"`` key.
    The cross-encoder scores every ``(query, doc.text)`` pair and returns
    the top-k documents sorted by descending relevance score.

    Args:
        query: The original user query.
        documents: Candidate documents from the hybrid search stage.
            Each dict must contain a ``"text"`` key.
        top_k: Number of top results to return after reranking.

    Returns:
        List of document dicts (subset of *documents*), each enriched
        with a ``"rerank_score"`` key, sorted best-first.
    """
    if not documents:
        logger.warning("No documents to rerank — returning empty list")
        return []

    logger.info(
        "Reranking %d documents for query=%r (top_k=%d)",
        len(documents),
        query,
        top_k,
    )

    model = _get_cross_encoder()

    # Build (query, document_text) pairs for the cross-encoder.
    pairs = [(query, doc["text"]) for doc in documents]

    try:
        scores = model.predict(pairs)
    except Exception:
        logger.exception("Cross-encoder prediction failed — returning original order")
        return documents[:top_k]

    # Attach scores and sort.
    scored_docs: list[dict] = []
    for doc, score in zip(documents, scores):
        entry = dict(doc)
        entry["rerank_score"] = round(float(score), 6)
        scored_docs.append(entry)

    scored_docs.sort(key=lambda d: d["rerank_score"], reverse=True)
    result = scored_docs[:top_k]

    logger.info(
        "Reranking complete — top score=%.4f, bottom score=%.4f",
        result[0]["rerank_score"] if result else 0.0,
        result[-1]["rerank_score"] if result else 0.0,
    )
    return result
