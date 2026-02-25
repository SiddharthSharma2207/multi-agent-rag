"""Centralised application settings loaded from environment variables.

Uses ``pydantic-settings`` so that every value can be overridden via a
``.env`` file or exported shell variables.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Application-wide configuration.

    All fields are read from environment variables (case-insensitive).
    A ``.env`` file in the project root is loaded automatically.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ----- API Keys -------------------------------------------------------- #
    google_api_key: str = ""
    groq_api_key: str = ""

    # ----- Qdrant ---------------------------------------------------------- #
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "document_collection"

    # ----- Embedding ------------------------------------------------------- #
    embedding_model_name: str = "BAAI/bge-base-en-v1.5"

    # ----- Reranker -------------------------------------------------------- #
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k_retrieval: int = 20
    top_k_rerank: int = 5

    # ----- LLM Models ----------------------------------------------------- #
    root_model: str = "google_genai:gemini-2.0-flash"
    subagent_model: str = "groq:llama-3.3-70b-versatile"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton of application settings.

    Using ``lru_cache`` ensures the ``.env`` file is read only once.
    """
    settings = Settings()
    logger.info(
        "Settings loaded — qdrant=%s, collection=%s, root_model=%s, subagent_model=%s",
        settings.qdrant_url,
        settings.qdrant_collection,
        settings.root_model,
        settings.subagent_model,
    )
    return settings
