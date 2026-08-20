"""Extraction agents, one per experiential domain.

Each agent is a single stateless model call with a fixed prompt -- no tool use,
no memory, no inter-agent communication. See `base.DomainAgent`.
"""
from .base import DomainAgent, ParseError, Triple, parse_payload, split_edge, to_triples
from .prompts import PROMPT_SHA256, PROMPTS, unmodified, verify_prompts
from .providers import (
    AnthropicProvider,
    Completion,
    OpenAICompatibleProvider,
    Provider,
    ReplayProvider,
    build_provider,
)

__all__ = [
    "PROMPTS",
    "PROMPT_SHA256",
    "AnthropicProvider",
    "Completion",
    "DomainAgent",
    "OpenAICompatibleProvider",
    "ParseError",
    "Provider",
    "ReplayProvider",
    "Triple",
    "build_provider",
    "parse_payload",
    "split_edge",
    "to_triples",
    "unmodified",
    "verify_prompts",
]
