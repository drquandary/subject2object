"""Configuration for the Subject2Object pipeline.

Every published parameter is a field here with the value used in the paper as its
default. Overriding a default is therefore an explicit, recorded act: the resolved
config is hashed into the run manifest, so any deviation from the published
settings is visible in the provenance record.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

DOMAINS = ("emotional", "conceptual", "sensory")


@dataclass
class ExtractionConfig:
    """Stage 2. Defaults reproduce the published extraction."""

    model: str = "claude-sonnet-4-20250514"
    max_tokens: int = 4096
    #: The paper's extraction did not set a temperature, and the proxy in use was
    #: not instrumented, so the effective value was unrecoverable. This framework
    #: therefore requires an explicit value and records it in the manifest.
    temperature: float = 1.0
    bootstrap_runs: int = 10
    max_concurrent: int = 5
    max_retries: int = 3
    retry_base_delay: float = 2.0
    provider: str = "anthropic"
    base_url: str | None = None
    domains: tuple[str, ...] = DOMAINS
    #: With provider="replay", the database of recorded extractions to serve.
    #: Defaults to the run's own database when unset.
    replay_db: str | None = None


@dataclass
class ConsistencyConfig:
    """Stage 3. See Supplementary S6."""

    #: A triple is retained when its four-component composite score reaches this
    #: value. This is a score cutoff, not a minimum number of extraction runs.
    threshold: float = 0.50


@dataclass
class NormalizationConfig:
    """Stage 4. See Supplementary S7."""

    lemmatize_nodes: bool = True
    #: Fail the stage if any relation label cannot be mapped to a family. The
    #: published run mapped 320/320, so an unmapped label means the extraction
    #: produced vocabulary the lookup table has not seen.
    strict: bool = True


@dataclass
class FoilConfig:
    """Stage 5. See Supplementary S8."""

    #: Target cosine similarity between a real triple and its decoy.
    target_similarity: float = 0.30
    similarity_tolerance: float = 0.10
    embeddings_path: str | None = None
    foils_per_real: int = 1
    seed: int = 42


@dataclass
class NetworkConfig:
    """Stage 6. See Supplementary S10."""

    #: Mean degree is reported as 2E/N over collapsed directed edges.
    degree_convention: str = "2E/N"
    bootstrap_resamples: int = 2000
    seed: int = 42


@dataclass
class Config:
    run_id: str = "default"
    input_csv: str = "data/responses.csv"
    text_column: str | None = None
    id_column: str | None = None
    output_dir: str = "output"
    db_path: str | None = None
    seed: int = 42

    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    consistency: ConsistencyConfig = field(default_factory=ConsistencyConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    foils: FoilConfig = field(default_factory=FoilConfig)
    networks: NetworkConfig = field(default_factory=NetworkConfig)

    def __post_init__(self) -> None:
        if self.db_path is None:
            self.db_path = str(Path(self.output_dir) / "semantic_networks.db")

    # -------------------------------------------------------------- loading
    @classmethod
    def load(cls, path: str | Path | None = None, **overrides: Any) -> Config:
        data: dict[str, Any] = {}
        if path is not None:
            if yaml is None:
                raise RuntimeError("PyYAML is required to load a config file")
            with open(path) as fh:
                data = yaml.safe_load(fh) or {}
        data.update(overrides)
        nested = {
            "extraction": ExtractionConfig,
            "consistency": ConsistencyConfig,
            "normalization": NormalizationConfig,
            "foils": FoilConfig,
            "networks": NetworkConfig,
        }
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key in nested and isinstance(value, dict):
                kwargs[key] = nested[key](**value)
            else:
                kwargs[key] = value
        cfg = cls(**kwargs)
        cfg.apply_env()
        return cfg

    def apply_env(self) -> None:
        """Read only transport settings from the environment.

        Scientific parameters are deliberately NOT environment-overridable: a
        threshold that can change via a shell variable is a threshold that will
        not appear in the manifest diff.
        """
        base = os.getenv("ANTHROPIC_BASE_URL")
        if base:
            self.extraction.base_url = base

    # ----------------------------------------------------------- provenance
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        """Stable hash of every scientific parameter."""
        payload = self.to_dict()
        payload.pop("output_dir", None)
        payload.pop("db_path", None)
        blob = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]
