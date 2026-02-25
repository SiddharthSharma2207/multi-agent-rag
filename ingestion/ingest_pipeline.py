"""
End-to-end ingestion pipeline.

Orchestrates PDF extraction → hierarchical chunking → JSONL export →
embedding & upsert into Qdrant.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from ingestion.chunker import HierarchicalChunker
from ingestion.embedder import QdrantEmbedder
from ingestion.pdf_extractor import PDFExtractor
from models import IngestionResult, TextChunk

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Wires together extraction, chunking, and embedding stages."""

    def __init__(
        self,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "legal_chunks",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        self._extractor = PDFExtractor()
        self._chunker = HierarchicalChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self._embedder = QdrantEmbedder(
            qdrant_url=qdrant_url,
            collection_name=collection_name,
            embedding_model=embedding_model,
        )

        logger.info("IngestionPipeline initialised")

    # ------------------------------------------------------------------ #
    #  Public API                                                         #
    # ------------------------------------------------------------------ #

    def run(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
    ) -> IngestionResult:
        """Execute the full ingestion pipeline.

        1. Extract pages from every PDF in *input_dir*.
        2. Chunk pages into overlapping text segments.
        3. Save chunks as JSONL in *output_dir*.
        4. Embed chunks and upsert into Qdrant.

        Args:
            input_dir: Directory containing raw PDF files.
            output_dir: Directory for processed JSONL output.

        Returns:
            An ``IngestionResult`` with summary statistics.
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        result = IngestionResult()

        # -- Step 1: Extract ------------------------------------------------
        logger.info("Step 1/3 — Extracting PDFs from '%s'", input_dir)
        try:
            documents = self._extractor.extract_directory(input_dir)
        except Exception as exc:
            error_msg = f"Extraction failed: {exc}"
            logger.exception(error_msg)
            result.errors.append(error_msg)
            return result

        if not documents:
            logger.warning("No documents extracted — pipeline complete")
            return result

        result.files_processed = len(documents)

        # -- Step 2: Chunk ---------------------------------------------------
        logger.info("Step 2/3 — Chunking %d document(s)", len(documents))
        all_chunks: list[TextChunk] = []

        for filename, pages in documents.items():
            try:
                chunks = self._chunker.chunk_pages(pages, source_file=filename)
                all_chunks.extend(chunks)

                # Save per-file JSONL
                jsonl_name = Path(filename).stem + ".jsonl"
                self._chunker.save_chunks_jsonl(
                    chunks, output_dir / jsonl_name
                )
            except Exception as exc:
                error_msg = f"Chunking failed for '{filename}': {exc}"
                logger.exception(error_msg)
                result.errors.append(error_msg)

        result.total_chunks = len(all_chunks)
        logger.info("Total chunks produced: %d", result.total_chunks)

        # -- Step 3: Embed & upsert -----------------------------------------
        logger.info("Step 3/3 — Embedding and upserting into Qdrant")
        try:
            result.points_upserted = self._embedder.embed_and_upsert(all_chunks)
        except Exception as exc:
            error_msg = f"Embedding/upsert failed: {exc}"
            logger.exception(error_msg)
            result.errors.append(error_msg)

        # -- Done ------------------------------------------------------------
        logger.info(
            "Pipeline complete — files=%d, chunks=%d, upserted=%d, errors=%d",
            result.files_processed,
            result.total_chunks,
            result.points_upserted,
            len(result.errors),
        )
        return result


# ====================================================================== #
#  CLI entry-point                                                        #
# ====================================================================== #

def main() -> None:
    """Run the ingestion pipeline from the command line."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    load_dotenv()

    project_root = Path(__file__).resolve().parent.parent
    input_dir = project_root / "data" / "raw"
    output_dir = project_root / "data" / "processed"

    pipeline = IngestionPipeline(
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        collection_name=os.getenv("QDRANT_COLLECTION", "legal_chunks"),
        embedding_model=os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5"),
    )

    result = pipeline.run(input_dir, output_dir)

    print("\n" + "=" * 60)
    print("  INGESTION SUMMARY")
    print("=" * 60)
    print(f"  Files processed :  {result.files_processed}")
    print(f"  Chunks created  :  {result.total_chunks}")
    print(f"  Points upserted :  {result.points_upserted}")
    if result.errors:
        print(f"  Errors          :  {len(result.errors)}")
        for err in result.errors:
            print(f"    • {err}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
