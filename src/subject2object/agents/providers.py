"""Model providers.

The pipeline talks to one small interface, so the extraction stage can run
against the Anthropic API, any OpenAI-compatible endpoint, or a replay of
recorded outputs. The replay provider is what makes the published run
reproducible offline: given the study database, the whole pipeline can be
re-executed with no API key and no network access.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class Completion:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int | None = None


class Provider(Protocol):
    name: str

    def complete(
        self, prompt: str, *, model: str, max_tokens: int, temperature: float
    ) -> Completion: ...


class AnthropicProvider:
    """The provider used in the published run."""

    name = "anthropic"

    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        try:
            from anthropic import Anthropic
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "The anthropic package is required. Install with: pip install 'subject2object[anthropic]'"
            ) from exc
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        kwargs: dict[str, Any] = {"api_key": key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = Anthropic(**kwargs)
        self.base_url = base_url

    def complete(self, prompt, *, model, max_tokens, temperature) -> Completion:
        t0 = time.perf_counter()
        msg = self._client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        dt = int((time.perf_counter() - t0) * 1000)
        usage = getattr(msg, "usage", None)
        return Completion(
            text=msg.content[0].text,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            latency_ms=dt,
        )


class OpenAICompatibleProvider:
    """Any endpoint speaking the OpenAI chat-completions API."""

    name = "openai"

    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "The openai package is required. Install with: pip install 'subject2object[openai]'"
            ) from exc
        self._client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY", "not-needed"),
            base_url=base_url,
        )
        self.base_url = base_url

    def complete(self, prompt, *, model, max_tokens, temperature) -> Completion:
        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        dt = int((time.perf_counter() - t0) * 1000)
        usage = getattr(resp, "usage", None)
        return Completion(
            text=resp.choices[0].message.content or "",
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            latency_ms=dt,
        )


class ReplayProvider:
    """Serve recorded extractions from a prior database.

    This is how the published result is reproduced without model access: the
    downstream stages consume identical inputs, so consistency filtering,
    normalization, foils and networks are verified end to end offline.
    """

    name = "replay"

    def __init__(self, db_path: str):
        import sqlite3
        import threading

        self._sqlite = sqlite3
        self._db_path = db_path
        # One connection per thread: SQLite connection objects cannot cross
        # threads, and the extraction stage is a thread pool.
        self._local = threading.local()
        self.base_url = None

    @property
    def _conn(self):
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._sqlite.connect(self._db_path)
            conn.row_factory = self._sqlite.Row
            self._local.conn = conn
        return conn

    def fetch(self, response_id: int, bootstrap_run: int, network_type: str) -> list[dict] | None:
        row = self._conn.execute(
            """SELECT run_id FROM runs
               WHERE response_id=? AND bootstrap_run=? AND network_type=? AND status='success'""",
            (response_id, bootstrap_run, network_type),
        ).fetchone()
        if row is None:
            return None
        rels = self._conn.execute(
            """SELECT node_1, node_2, edge_label, edge_context, edge_full, context_text
               FROM relationships WHERE run_id=?""",
            (row["run_id"],),
        ).fetchall()
        return [dict(r) for r in rels]

    def complete(self, prompt, *, model, max_tokens, temperature) -> Completion:  # pragma: no cover
        raise NotImplementedError("ReplayProvider serves records via fetch(), not complete()")


def build_provider(name: str, base_url: str | None = None, **kw: Any) -> Provider:
    if name == "anthropic":
        return AnthropicProvider(base_url=base_url, **kw)
    if name in {"openai", "openai-compatible"}:
        return OpenAICompatibleProvider(base_url=base_url, **kw)
    if name == "replay":
        return ReplayProvider(**kw)
    raise ValueError(f"unknown provider {name!r}")
