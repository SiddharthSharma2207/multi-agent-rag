"""
Embedding and vector DB storage with Qdrant.

Uses ``fastembed`` (bundled with ``qdrant-client[fastembed]``) for local
embedding and creates a **full-text payload index** on the ``text`` field
so both vector similarity and keyword search are available.
"""

from __future__ import annotations

import logging
from typing import Any

from qdrant_client import QdrantClient, models as qmodels

from models import TextChunk

logger = logging.getLogger(__name__)

# Mapping of common fastembed model names to their output dimensions.
_MODEL_DIMENSIONS: dict[str, int] = {
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-base-en-v1.5": 768,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
}

_DEFAULT_MODEL = "BAAI/bge-base-en-v1.5"


class QdrantEmbedder:
    """Embeds text chunks and upserts them into a Qdrant collection.

    The collection is created automatically on first use and a full-text
    payload index is added to the ``text`` field so that both semantic
    (vector) and keyword (full-text) search are supported.
    """

    def __init__(
        self,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "legal_chunks",
        embedding_model: str = _DEFAULT_MODEL,
    ) -> None:
        self._qdrant_url = qdrant_url
        self._collection_name = collection_name
        self._embedding_model = embedding_model
        self._vector_dim = _MODEL_DIMENSIONS.get(embedding_model, 384)

        self._client = QdrantClient(
            url=qdrant_url,
            prefer_grpc=False,
        )

        # Lazy-init the fastembed encoder on first use.
        self._encoder: Any | None = None

        logger.info(
            "QdrantEmbedder initialised (url=%s, collection=%s, model=%s, dim=%d)",
            qdrant_url,
            collection_name,
            embedding_model,
            self._vector_dim,
        )

    # ------------------------------------------------------------------ #
    #  Collection / index setup                                           #
    # ------------------------------------------------------------------ #

    def _ensure_collection(self) -> None:
        """Create the Qdrant collection if it does not already exist."""
        collections = [
            c.name for c in self._client.get_collections().collections
        ]
        if self._collection_name in collections:
            logger.info("Collection '%s' already exists", self._collection_name)
            return

        self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config=qmodels.VectorParams(
                size=self._vector_dim,
                distance=qmodels.Distance.COSINE,
            ),
        )
        logger.info(
            "Created collection '%s' (dim=%d, cosine)",
            self._collection_name,
            self._vector_dim,
        )

    def _create_full_text_index(self) -> None:
        """Create a payload text index on the ``text`` field.

        This enables Qdrant's full-text search capability using the
        ``word`` tokenizer with lowercase normalisation.
        """
        try:
            self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name="text",
                field_schema=qmodels.TextIndexParams(
                    type=qmodels.TextIndexType.TEXT,
                    tokenizer=qmodels.TokenizerType.WORD,
                    min_token_len=2,
                    lowercase=True,
                ),
            )
            logger.info(
                "Full-text index created on 'text' field in '%s'",
                self._collection_name,
            )
        except Exception:
            # Index may already exist from a previous run — that's fine.
            logger.debug(
                "Full-text index on 'text' may already exist in '%s'",
                self._collection_name,
            )

    # ------------------------------------------------------------------ #
    #  Embedding helpers                                                  #
    # ------------------------------------------------------------------ #

    def _get_encoder(self) -> Any:
        """Return (and lazily initialise) the fastembed encoder."""
        if self._encoder is None:
            from fastembed import TextEmbedding

            self._encoder = TextEmbedding(model_name=self._embedding_model)
            logger.info("Fastembed model '%s' loaded", self._embedding_model)
        return self._encoder

    def _encode_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of texts into embedding vectors."""
        encoder = self._get_encoder()
        embeddings = list(encoder.embed(texts))
        # fastembed returns numpy arrays; convert to plain lists.
        return [emb.tolist() for emb in embeddings]

    # ------------------------------------------------------------------ #
    #  Public API                                                         #
    # ------------------------------------------------------------------ #

    def embed_and_upsert(
        self,
        chunks: list[TextChunk],
        batch_size: int = 64,
    ) -> int:
        """Embed chunks and upsert them into Qdrant.

        Each point's payload contains the full ``text`` (indexed for
        full-text search) and all chunk metadata.

        Args:
            chunks: Text chunks to embed and store.
            batch_size: Number of chunks to process per batch.

        Returns:
            Total number of points upserted.
        """
        if not chunks:
            logger.warning("No chunks to embed — nothing to upsert")
            return 0

        # Ensure infrastructure is ready.
        self._ensure_collection()
        self._create_full_text_index()

        total_upserted = 0

        for batch_start in range(0, len(chunks), batch_size):
            batch = chunks[batch_start : batch_start + batch_size]
            texts = [c.text for c in batch]

            try:
                vectors = self._encode_texts(texts)
            except Exception:
                logger.exception(
                    "Embedding failed for batch starting at index %d",
                    batch_start,
                )
                continue

            points = [
                qmodels.PointStruct(
                    id=chunk.chunk_id,
                    vector=vector,
                    payload={
                        "text": chunk.text,
                        "source_file": chunk.metadata.source_file,
                        "page_number": chunk.metadata.page_number,
                        "chunk_index": chunk.metadata.chunk_index,
                        "total_chunks": chunk.metadata.total_chunks,
                        "heading": chunk.metadata.heading,
                    },
                )
                for chunk, vector in zip(batch, vectors)
            ]

            self._client.upsert(
                collection_name=self._collection_name,
                points=points,
            )

            total_upserted += len(points)
            logger.info(
                "Upserted batch %d–%d (%d points so far)",
                batch_start,
                batch_start + len(batch) - 1,
                total_upserted,
            )

        logger.info(
            "Finished upserting %d points into '%s'",
            total_upserted,
            self._collection_name,
        )
        return total_upserted
