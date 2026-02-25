"""Pydantic models for the ingestion pipeline."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field
from uuid import UUID


class PageContent(BaseModel):
    """Represents extracted text from a single PDF page."""

    page_number: int = Field(..., description="1-indexed page number")
    text: str = Field(..., description="Extracted raw text from the page")
    metadata: dict = Field(
        default_factory=dict,
        description="Additional metadata (source_file, total_pages, etc.)",
    )


class ChunkMetadata(BaseModel):
    """Metadata attached to every text chunk for traceability."""

    source_file: str = Field(..., description="Original PDF filename")
    page_number: int = Field(..., description="Page the chunk originated from")
    chunk_index: int = Field(..., description="Sequential index of the chunk within the document")
    total_chunks: int = Field(..., description="Total number of chunks produced from the document")
    heading: Optional[str] = Field(
        default=None,
        description="Nearest section heading, if detected",
    )


class TextChunk(BaseModel):
    """A single text chunk ready for embedding and storage."""

    chunk_id: UUID = Field(..., description="Unique identifier for the chunk")
    text: str = Field(..., description="The chunk text content")
    metadata: ChunkMetadata


class IngestionResult(BaseModel):
    """Summary statistics returned after a full ingestion run."""

    files_processed: int = 0
    total_chunks: int = 0
    points_upserted: int = 0
    errors: list[str] = Field(default_factory=list)
