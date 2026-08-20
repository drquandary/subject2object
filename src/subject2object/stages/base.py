"""Stage protocol.

Every stage is a file-to-file (or table-to-table) transformation with a declared
name, declared outputs, and an `is_complete` check. That check is what makes the
pipeline resumable: a run can be interrupted at any point and restarted, and
each stage decides whether its work already exists.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import Config
from ..store import Store


@dataclass
class StageResult:
    stage: str
    status: str
    detail: dict[str, Any] = field(default_factory=dict)
    outputs: list[str] = field(default_factory=list)


class Stage:
    name: str = "stage"
    #: Filenames (relative to output_dir) this stage writes.
    produces: tuple[str, ...] = ()

    def __init__(self, config: Config, store: Store):
        self.config = config
        self.store = store
        self.out_dir = Path(config.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- contract
    def is_complete(self) -> bool:
        """True when this stage's outputs already exist."""
        return bool(self.produces) and all((self.out_dir / p).exists() for p in self.produces)

    def run(self) -> StageResult:  # pragma: no cover
        raise NotImplementedError

    # -------------------------------------------------------------- helpers
    def path(self, name: str) -> Path:
        return self.out_dir / name

    def execute(self, force: bool = False) -> StageResult:
        """Run with skip-if-complete semantics and provenance logging."""
        if not force and self.is_complete():
            return StageResult(self.name, "skipped", {"reason": "outputs already present"},
                               [str(self.path(p)) for p in self.produces])
        started = _dt.datetime.now(_dt.timezone.utc).isoformat()
        try:
            result = self.run()
        except Exception as exc:
            self.store.log_stage(
                run_id=self.config.run_id, stage=self.name, status="failed",
                started_at=started, finished_at=_dt.datetime.now(_dt.timezone.utc).isoformat(),
                config_hash=self.config.fingerprint(), detail={"error": repr(exc)},
            )
            raise
        self.store.log_stage(
            run_id=self.config.run_id, stage=self.name, status=result.status,
            started_at=started, finished_at=_dt.datetime.now(_dt.timezone.utc).isoformat(),
            config_hash=self.config.fingerprint(), detail=result.detail,
        )
        return result
