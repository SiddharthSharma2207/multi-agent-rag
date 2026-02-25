"""Root orchestrating agent — wires all sub-agents together.

Creates the top-level ``create_deep_agent`` that delegates to the
retriever, reasoning, and citation-validator sub-agents following a
structured pipeline: retrieve → reason → validate → respond.
"""

from __future__ import annotations

import logging
import os

from dotenv import load_dotenv
from deepagents import create_deep_agent

from config.prompts import ROOT_PROMPT
from config.settings import get_settings
from agents.retriever import build_retriever_subagent
from agents.reasoning import build_reasoning_subagent
from agents.citation_validator import build_citation_validator_subagent

logger = logging.getLogger(__name__)

# Ensure .env vars are available before agent construction.
load_dotenv()

# Map GEMINI_API_KEY → GOOGLE_API_KEY if the latter is not already set,
# because LangChain's google-genai integration expects GOOGLE_API_KEY.
if not os.environ.get("GOOGLE_API_KEY") and os.environ.get("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
    logger.info("Mapped GEMINI_API_KEY → GOOGLE_API_KEY")


def build_root_agent():
    """Build and return the compiled root agent graph.

    The root agent uses **Gemini** as its LLM and delegates to three
    specialised sub-agents running on **Groq**:

    1. ``retriever-agent`` — hybrid search + reranking
    2. ``reasoning-agent`` — synthesis with citations
    3. ``citation-validator-agent`` — claim verification

    Returns:
        A ``CompiledStateGraph`` ready to be invoked.
    """
    settings = get_settings()

    retriever = build_retriever_subagent()
    reasoning = build_reasoning_subagent()
    validator = build_citation_validator_subagent()

    agent = create_deep_agent(
        model=settings.root_model,
        system_prompt=ROOT_PROMPT,
        subagents=[retriever, reasoning, validator],
        name="rag-root-agent",
    )

    logger.info(
        "Root agent built (model=%s) with %d sub-agents",
        settings.root_model,
        3,
    )
    return agent


# Module-level instance for direct import / CLI usage.
root_agent = build_root_agent()
