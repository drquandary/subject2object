"""The pipeline: run the six stages in order, resumably.

    from subject2object import Config, Pipeline
    pipe = Pipeline(Config.load("config/study.yaml"))
    pipe.run()                      # all stages, skipping completed ones
    pipe.run(only=["networks"])     # a single stage
    pipe.run(force=True)            # ignore existing outputs

Every run writes `manifest.json`: the resolved configuration, its fingerprint,
prompt checksums, per-stage status and outputs, and library versions. That file
is the provenance record — two runs with the same manifest fingerprint used the
same scientific parameters.
"""
from __future__ import annotations

import datetime as _dt
import json
import platform
from collections.abc import Iterable
from pathlib import Path

from .agents.prompts import PROMPT_SHA256, verify_prompts
from .config import Config
from .stages import STAGE_BY_NAME, STAGES, StageResult
from .store import Store

MANIFEST = "manifest.json"


class Pipeline:
    def __init__(self, config: Config, store: Store | None = None):
        self.config = config
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        self.store = store or Store(config.db_path)
        self.results: list[StageResult] = []

    # ------------------------------------------------------------------ run
    def run(
        self,
        only: Iterable[str] | None = None,
        skip: Iterable[str] | None = None,
        force: bool = False,
        through: str | None = None,
    ) -> list[StageResult]:
        selected = list(STAGES)
        if through:
            names = [s.name for s in STAGES]
            if through not in names:
                raise KeyError(f"unknown stage {through!r}; expected one of {names}")
            selected = selected[: names.index(through) + 1]
        if only:
            only = set(only)
            unknown = only - set(STAGE_BY_NAME)
            if unknown:
                raise KeyError(f"unknown stage(s) {sorted(unknown)}; "
                               f"expected {sorted(STAGE_BY_NAME)}")
            selected = [s for s in selected if s.name in only]
        if skip:
            selected = [s for s in selected if s.name not in set(skip)]

        self.results = []
        for cls in selected:
            stage = cls(self.config, self.store)
            result = stage.execute(force=force)
            self.results.append(result)
            self._emit(result)
        self.write_manifest()
        return self.results

    def _emit(self, r: StageResult) -> None:
        mark = {"ok": "done", "skipped": "skip", "partial": "partial"}.get(r.status, r.status)
        detail = ", ".join(f"{k}={v}" for k, v in r.detail.items()
                           if not isinstance(v, (dict, list)))
        print(f"[{mark:>7}] {r.stage:<12} {detail[:130]}")
        if r.status == "skipped" and "note" in r.detail:
            print(f"          -> {r.detail['note']}")

    # ---------------------------------------------------------- provenance
    def manifest(self) -> dict:
        try:
            import networkx
            import pandas
            versions = {"pandas": pandas.__version__, "networkx": networkx.__version__}
        except ImportError:  # pragma: no cover
            versions = {}
        return {
            "run_id": self.config.run_id,
            "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "config_fingerprint": self.config.fingerprint(),
            "config": self.config.to_dict(),
            "prompts": {
                "sha256": PROMPT_SHA256,
                "matches_published": verify_prompts(),
            },
            "stages": [
                {"stage": r.stage, "status": r.status, "detail": r.detail, "outputs": r.outputs}
                for r in self.results
            ],
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                **versions,
            },
        }

    def write_manifest(self) -> Path:
        path = Path(self.config.output_dir) / MANIFEST
        path.write_text(json.dumps(self.manifest(), indent=2, default=str))
        return path

    def status(self) -> dict[str, bool]:
        """Which stages already have their outputs."""
        return {cls.name: cls(self.config, self.store).is_complete() for cls in STAGES}
