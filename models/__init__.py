"""Data models for the legal RAG pipeline (ingestion + agents)."""

from models.ingestion_models import (
    ChunkMetadata,
    IngestionResult,
    PageContent,
    TextChunk,
)
from models.agent_models import (
    AgentResponse,
    Citation,
    RetrievalContext,
    SearchResult,
)

__all__ = [
    # Ingestion models
    "PageContent",
    "ChunkMetadata",
    "TextChunk",
    "IngestionResult",
    # Agent models
    "SearchResult",
    "RetrievalContext",
    "Citation",
    "AgentResponse",
]
