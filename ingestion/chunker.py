"""
Hierarchical text chunking for legal documents.

Uses LangChain's ``RecursiveCharacterTextSplitter`` with separators tuned
for legal prose (section breaks, paragraphs, sentences).
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from pathlib import Path
from uuid import UUID

from langchain_text_splitters import RecursiveCharacterTextSplitter

from models import ChunkMetadata, PageContent, TextChunk


logger = logging.getLogger(__name__)

# Default separators ordered from coarsest to finest granularity.
# Works well for legal text which is heavy on numbered sections and paragraphs.
_LEGAL_SEPARATORS: list[str] = [
    "\n\n",   # paragraph / section break
    "\n",     # line break
    ". ",     # sentence boundary
    " ",      # word boundary
]


class HierarchicalChunker:
    """Splits extracted pages into overlapping text chunks."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: list[str] | None = None,
    ) -> None:
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._separators = separators or _LEGAL_SEPARATORS

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            separators=self._separators,
            length_function=len,
            is_separator_regex=False,
        )

        logger.info(
            "HierarchicalChunker initialised (size=%d, overlap=%d)",
            self._chunk_size,
            self._chunk_overlap,
        )

    # ------------------------------------------------------------------ #
    #  Public API                                                         #
    # ------------------------------------------------------------------ #

    def chunk_pages(
        self,
        pages: list[PageContent],
        source_file: str,
    ) -> list[TextChunk]:
        """Split a sequence of ``PageContent`` objects into ``TextChunk``s.

        Args:
            pages: Pages extracted from a single PDF.
            source_file: The originating filename (used in metadata).

        Returns:
            Flat list of ``TextChunk`` objects with sequential indices.
        """
        if not pages:
            logger.warning("No pages to chunk for '%s'", source_file)
            return []

        all_chunks: list[TextChunk] = []

        for page in pages:
            splits = self._splitter.split_text(page.text)
            for split_text in splits:
                chunk_id=uuid.uuid4()
                all_chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,  # placeholder — set below
                        text=split_text,
                        metadata=ChunkMetadata(
                            source_file=source_file,
                            page_number=page.page_number,
                            chunk_index=0,  # placeholder
                            total_chunks=0,  # placeholder
                            heading=self._detect_heading(split_text),
                        ),
                    )
                )

        # Assign sequential indices and stable chunk IDs.
        total = len(all_chunks)
        for idx, chunk in enumerate(all_chunks):
            chunk.metadata.chunk_index = idx
            chunk.metadata.total_chunks = total
            # chunk.chunk_id = self._make_chunk_id(source_file, idx)

        logger.info(
            "Chunked '%s': %d pages → %d chunks",
            source_file,
            len(pages),
            total,
        )
        return all_chunks

    def save_chunks_jsonl(
        self,
        chunks: list[TextChunk],
        output_path: str | Path,
    ) -> Path:
        """Persist chunks as newline-delimited JSON (JSONL).

        Args:
            chunks: Chunks to serialise.
            output_path: Destination file path.

        Returns:
            The resolved ``Path`` where the file was written.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as fh:
            for chunk in chunks:
                fh.write(chunk.model_dump_json() + "\n")

        logger.info("Saved %d chunks to '%s'", len(chunks), output_path)
        return output_path

    # ------------------------------------------------------------------ #
    #  Helpers                                                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _make_chunk_id(source_file: str, index: int) -> str:
        """Deterministic ID based on filename + index."""
        raw = f"{source_file}::{index}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    @staticmethod
    def _detect_heading(text: str) -> str | None:
        """Return the first line if it looks like a heading.

        A simple heuristic: if the first line is short (≤120 chars) and
        all-uppercase or starts with a digit / 'ARTICLE' / 'SECTION' etc.,
        treat it as a heading.
        """
        first_line = text.split("\n", 1)[0].strip()
        if not first_line or len(first_line) > 120:
            return None

        upper = first_line.upper()
        if (
            first_line.isupper()
            or upper.startswith(("ARTICLE", "SECTION", "CHAPTER", "PART", "SCHEDULE"))
            or (first_line[0].isdigit() and "." in first_line[:6])
        ):
            return first_line
        return None
