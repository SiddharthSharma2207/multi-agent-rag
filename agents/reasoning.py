"""Reasoning / synthesis sub-agent definition.

Exports a sub-agent dict for ``create_deep_agent``'s ``subagents``
parameter.  This agent synthesises grounded, cited answers from
retrieved document chunks.
"""

from __future__ import annotations

import logging

from config.prompts import REASONING_PROMPT
from config.settings import get_settings
from tools.citation_formatter import format_citations

logger = logging.getLogger(__name__)


def build_reasoning_subagent() -> dict:
    """Build and return the reasoning sub-agent configuration dict.

    Returns:
        A dict compatible with the ``subagents`` parameter of
        ``create_deep_agent``.
    """
    settings = get_settings()

    subagent = {
        "name": "reasoning-agent",
        "description": (
            "Synthesises a clear, accurate, and well-structured answer "
            "grounded exclusively in retrieved document chunks, with "
            "inline citations in [Source: file, Page N] format."
        ),
        "system_prompt": REASONING_PROMPT,
        "tools": [format_citations],
        "model": settings.subagent_model,
    }

    logger.info(
        "Reasoning sub-agent configured (model=%s)",
        settings.subagent_model,
    )
    return subagent
