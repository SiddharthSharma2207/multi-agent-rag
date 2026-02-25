"""Retriever sub-agent definition.

Exports a sub-agent dict for ``create_deep_agent``'s ``subagents``
parameter.  This agent specialises in retrieving and reranking
relevant document chunks for a user query.
"""

from __future__ import annotations

import logging

from config.prompts import RETRIEVER_PROMPT
from config.settings import get_settings
from tools.hybrid_search import hybrid_search
from tools.reranker import rerank
from tools.doc_list import list_documents

logger = logging.getLogger(__name__)


def build_retriever_subagent() -> dict:
    """Build and return the retriever sub-agent configuration dict.

    Returns:
        A dict compatible with the ``subagents`` parameter of
        ``create_deep_agent``.
    """
    settings = get_settings()

    subagent = {
        "name": "retriever-agent",
        "description": (
            "Retrieves and reranks the most relevant document chunks "
            "for a given query using hybrid search (dense + BM25 + RRF) "
            "and cross-encoder reranking."
        ),
        "system_prompt": RETRIEVER_PROMPT,
        "tools": [hybrid_search, rerank, list_documents],
        "model": settings.subagent_model,
    }

    logger.info(
        "Retriever sub-agent configured (model=%s)",
        settings.subagent_model,
    )
    return subagent
