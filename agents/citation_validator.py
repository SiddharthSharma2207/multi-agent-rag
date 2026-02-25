"""Citation validator sub-agent definition.

Exports a sub-agent dict for ``create_deep_agent``'s ``subagents``
parameter.  This agent validates that every claim in a synthesised
answer is supported by the cited source chunks.
"""

from __future__ import annotations

import logging

from config.prompts import CITATION_VALIDATOR_PROMPT
from config.settings import get_settings

logger = logging.getLogger(__name__)


def build_citation_validator_subagent() -> dict:
    """Build and return the citation validator sub-agent configuration dict.

    This sub-agent has **no tools** — it relies on pure LLM reasoning
    to cross-check claims against source chunks.

    Returns:
        A dict compatible with the ``subagents`` parameter of
        ``create_deep_agent``.
    """
    settings = get_settings()

    subagent = {
        "name": "citation-validator-agent",
        "description": (
            "Validates that every factual claim in the synthesised "
            "answer has a matching inline citation and that the cited "
            "chunk actually supports the claim.  Flags hallucinations "
            "and unsupported statements."
        ),
        "system_prompt": CITATION_VALIDATOR_PROMPT,
        "tools": [],
        "model": settings.subagent_model,
    }

    logger.info(
        "Citation-validator sub-agent configured (model=%s)",
        settings.subagent_model,
    )
    return subagent
