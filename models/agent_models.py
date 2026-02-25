"""Pydantic models for the multi-agent RAG pipeline."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    """A single search hit returned by the hybrid search tool."""

    text: str = Field(..., description="The chunk text content")
    score: float = Field(..., description="Relevance score (RRF or reranker)")
    metadata: dict = Field(
        default_factory=dict,
        description="Chunk metadata (source_file, page_number, heading, etc.)",
    )


class RetrievalContext(BaseModel):
    """Ordered collection of ranked search results."""

    query: str = Field(..., description="The original user query")
    results: list[SearchResult] = Field(
        default_factory=list,
        description="Ranked search results, best first",
    )

    @property
    def is_empty(self) -> bool:
        return len(self.results) == 0


class Citation(BaseModel):
    """A structured citation referencing a source document."""

    source_file: str = Field(..., description="Original PDF filename")
    page_number: int = Field(..., description="Page the information came from")
    heading: Optional[str] = Field(
        default=None,
        description="Section heading, if available",
    )
    snippet: str = Field(
        default="",
        description="Short text excerpt supporting the claim",
    )

    def __str__(self) -> str:
        parts = [f"Source: {self.source_file}", f"Page {self.page_number}"]
        if self.heading:
            parts.append(f"Section: {self.heading}")
        return "[" + ", ".join(parts) + "]"


class AgentResponse(BaseModel):
    """Final response from the RAG pipeline."""

    answer: str = Field(..., description="Synthesised answer with inline citations")
    citations: list[Citation] = Field(
        default_factory=list,
        description="Structured citations used in the answer",
    )
    is_valid: bool = Field(
        default=True,
        description="Whether the citation validator approved the answer",
    )
    issues: list[str] = Field(
        default_factory=list,
        description="Issues found by the citation validator, if any",
    )
