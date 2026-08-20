"""The domain agent: one extraction call, parsed and validated.

Each agent is stateless. It owns a domain prompt, issues one model call per
(response, run), and returns validated triples. Concurrency, retries and
persistence belong to the extraction stage, not here — an agent is a pure
text-to-triples function so it can be unit-tested without a network.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .prompts import PROMPT_SHA256, build_message
from .providers import Provider

#: Relation labels arrive as "relationship in [sentence 3]: 'quoted text'".
#: The label is everything before the bracket or colon; the remainder is
#: retained as grounding evidence rather than discarded.
_EVIDENCE_SPLIT = re.compile(r"\s*[\[:]")
_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


@dataclass
class Triple:
    node_1: str
    node_2: str
    edge_label: str | None
    edge_context: str | None
    edge_full: str | None
    context_text: str | None

    def as_row(self) -> dict[str, Any]:
        return {
            "node_1": self.node_1,
            "node_2": self.node_2,
            "edge_label": self.edge_label,
            "edge_context": self.edge_context,
            "edge_full": self.edge_full,
            "context_text": self.context_text,
        }


class ParseError(ValueError):
    """The model returned something that is not a usable triple list."""


def parse_payload(text: str) -> list[dict[str, Any]]:
    """Extract a JSON list of objects from a model response.

    Tolerates a bare object, a fenced block, and leading/trailing prose, because
    all three occurred in the published run. Anything else raises, so a silent
    zero-triple result cannot be confused with a parse failure.
    """
    raw = text.strip()
    candidates = [raw]
    fenced = _FENCE.search(raw)
    if fenced:
        candidates.insert(0, fenced.group(1))
    start, end = raw.find("["), raw.rfind("]")
    if start != -1 and end > start:
        candidates.append(raw[start : end + 1])
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw[start : end + 1])

    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return [parsed]
        if isinstance(parsed, list):
            return [p for p in parsed if isinstance(p, dict)]
    raise ParseError(f"could not parse JSON from response: {raw[:200]!r}")


def split_edge(edge: Any) -> tuple[str | None, str | None, str | None]:
    """Return (label, evidence, full) from a raw edge string."""
    if edge is None:
        return None, None, None
    full = str(edge).strip()
    label = _EVIDENCE_SPLIT.split(full)[0].strip()
    evidence = full[len(label) :].lstrip(" :[").rstrip("]").strip() or None
    return (label or None), evidence, full


def to_triples(payload: list[dict[str, Any]]) -> list[Triple]:
    """Validate raw objects into triples.

    A record with null nodes is the prompt's documented signal for "no relation
    in this passage". It is dropped here and counts as a successful run with
    zero triples — which is exactly how the two zero-yield responses in the
    published sample behaved.
    """
    out: list[Triple] = []
    for obj in payload:
        n1, n2 = obj.get("node_1"), obj.get("node_2")
        if not n1 or not n2:
            continue
        label, evidence, full = split_edge(obj.get("edge"))
        out.append(
            Triple(
                node_1=str(n1).strip(),
                node_2=str(n2).strip(),
                edge_label=label,
                edge_context=evidence,
                edge_full=full,
                context_text=(str(obj["Context"]).strip() if obj.get("Context") else None),
            )
        )
    return out


class DomainAgent:
    """Extracts relational triples for one experiential domain.

    An "agent" here is deliberately minimal: one stateless model call with a
    fixed prompt. No tools, no memory across calls, no planning loop, and no
    communication with the other domain agents. The term is used in the
    multi-agent-systems sense of a specialized worker, and by analogy to a
    human coder assigned a single coding domain -- which is also how the
    method validates them (Cohen's kappa, d-prime against human raters).
    """

    def __init__(self, domain: str, provider: Provider):
        self.domain = domain
        self.provider = provider
        self.prompt_sha256 = PROMPT_SHA256[domain]

    def extract(
        self, response_text: str, *, model: str, max_tokens: int, temperature: float
    ) -> tuple[list[Triple], Any]:
        message = build_message(self.domain, response_text)
        completion = self.provider.complete(
            message, model=model, max_tokens=max_tokens, temperature=temperature
        )
        return to_triples(parse_payload(completion.text)), completion

    def __repr__(self) -> str:  # pragma: no cover
        return f"DomainAgent({self.domain!r}, prompt={self.prompt_sha256[:8]})"
