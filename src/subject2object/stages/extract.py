"""Stage 2 — extraction.

Three agents read each response `bootstrap_runs` times, one agent per domain.
The repeated reading is not redundancy: it is the sampling procedure that the
consistency filter in stage 3 depends on, so a deterministic model (temperature
0) would defeat the method. The stage warns when configured that way.

Work is resumable at the level of a single (response, run, domain) cell.
"""
from __future__ import annotations

import concurrent.futures as cf
import threading
import time
import warnings

from ..agents import DomainAgent, ParseError, build_provider
from ..agents.providers import ReplayProvider
from .base import Stage, StageResult


class ExtractStage(Stage):
    name = "extract"

    def _plan(self) -> list[tuple[int, int, str]]:
        done = self.store.completed_runs()
        cells = [
            (r["response_id"], run, dom)
            for r in self.store.responses()
            for run in range(1, self.config.extraction.bootstrap_runs + 1)
            for dom in self.config.extraction.domains
        ]
        return [c for c in cells if c not in done]

    def is_complete(self) -> bool:
        return self.store.count("responses") > 0 and not self._plan()

    def run(self) -> StageResult:
        cfg = self.config.extraction
        if cfg.temperature == 0:
            warnings.warn(
                "temperature=0 makes every bootstrap run identical, so the "
                "consistency filter in stage 3 cannot distinguish stable from "
                "unstable relations. The published method requires stochastic "
                "sampling.",
                stacklevel=2,
            )

        provider = build_provider(cfg.provider, base_url=cfg.base_url, **self._provider_kwargs())
        replay = isinstance(provider, ReplayProvider)
        agents = {d: DomainAgent(d, provider) for d in cfg.domains}
        texts = {r["response_id"]: r["response_text"] for r in self.store.responses()}

        pending = self._plan()
        lock = threading.Lock()
        counts = {"success": 0, "failed": 0, "triples": 0, "replayed": 0}

        def work(cell: tuple[int, int, str]) -> None:
            rid, run, dom = cell
            if replay:
                rows = provider.fetch(rid, run, dom)
                if rows is None:
                    with lock:
                        counts["failed"] += 1
                    self.store.record_run(rid, run, dom, "failed", [])
                    return
                self.store.record_run(rid, run, dom, "success", rows)
                with lock:
                    counts["success"] += 1
                    counts["replayed"] += 1
                    counts["triples"] += len(rows)
                return

            last_error = None
            for attempt in range(cfg.max_retries):
                try:
                    triples, completion = agents[dom].extract(
                        texts[rid], model=cfg.model,
                        max_tokens=cfg.max_tokens, temperature=cfg.temperature,
                    )
                except (ParseError, OSError, ValueError, RuntimeError) as exc:
                    # Broad by intent: transient API errors, rate limits and
                    # malformed responses are all retried, then recorded as a
                    # failed cell rather than aborting a multi-hour run.
                    last_error = exc
                    if attempt < cfg.max_retries - 1:
                        time.sleep(cfg.retry_base_delay ** attempt)
                    continue
                except Exception as exc:  # noqa: BLE001 - provider SDKs raise their own types
                    last_error = exc
                    if attempt < cfg.max_retries - 1:
                        time.sleep(cfg.retry_base_delay ** attempt)
                    continue
                self.store.record_run(rid, run, dom, "success", [t.as_row() for t in triples])
                self.store.log_call(
                    run_id=rid, provider=provider.name, model=cfg.model,
                    temperature=cfg.temperature, max_tokens=cfg.max_tokens,
                    base_url=getattr(provider, "base_url", None), attempt=attempt + 1,
                    latency_ms=completion.latency_ms,
                    input_tokens=completion.input_tokens,
                    output_tokens=completion.output_tokens,
                )
                with lock:
                    counts["success"] += 1
                    counts["triples"] += len(triples)
                return

            self.store.record_run(rid, run, dom, "failed", [])
            self.store.log_call(
                run_id=rid, provider=provider.name, model=cfg.model,
                temperature=cfg.temperature, max_tokens=cfg.max_tokens,
                base_url=getattr(provider, "base_url", None),
                attempt=cfg.max_retries, error=repr(last_error),
            )
            with lock:
                counts["failed"] += 1

        workers = 1 if replay else cfg.max_concurrent
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(work, pending))

        status = "ok" if counts["failed"] == 0 else "partial"
        return StageResult(
            self.name, status,
            {
                "cells_attempted": len(pending),
                "provider": provider.name,
                "model": cfg.model,
                "temperature": cfg.temperature,
                "bootstrap_runs": cfg.bootstrap_runs,
                **counts,
            },
        )

    def _provider_kwargs(self) -> dict:
        if self.config.extraction.provider == "replay":
            return {"db_path": self.config.extraction.replay_db or self.config.db_path}
        return {}
