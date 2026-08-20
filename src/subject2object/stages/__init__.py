"""The six pipeline stages, in run order."""
from .base import Stage, StageResult
from .consistency import ConsistencyStage
from .extract import ExtractStage
from .foils import FoilStage
from .ingest import IngestStage
from .networks import NetworkStage
from .normalize import NormalizeStage
from .validate import ValidateStage

#: Canonical run order (Supplementary S12.1).
STAGES: tuple[type[Stage], ...] = (
    IngestStage,
    ExtractStage,
    ConsistencyStage,
    NormalizeStage,
    FoilStage,
    ValidateStage,
    NetworkStage,
)

STAGE_BY_NAME = {s.name: s for s in STAGES}

__all__ = [
    "STAGES",
    "STAGE_BY_NAME",
    "ConsistencyStage",
    "ExtractStage",
    "FoilStage",
    "IngestStage",
    "NetworkStage",
    "NormalizeStage",
    "Stage",
    "StageResult",
    "ValidateStage",
]
