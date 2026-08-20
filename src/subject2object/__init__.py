"""Subject2Object — computational-phenomenological extraction of experiential networks.

Three language-model agents read short first-person reports, one agent per
experiential domain (emotional, conceptual, sensory), and extract relational
triples. Each report is read repeatedly; only relations that recur survive a
consistency filter. Surviving relations are normalized and assembled into
directed networks.

"Agent" here means a single stateless model call with a fixed prompt -- no tool
use, no memory, no inter-agent communication -- in the multi-agent-systems sense
of a specialized worker, and by analogy to a human coder assigned one domain.

Reference implementation for Vadala, "Extracting the nature of first-person
aesthetic experiences: A computational-phenomenological approach."

    from subject2object import Config, Pipeline
    Pipeline(Config.load("config/study.yaml")).run()
"""
from .config import (
    DOMAINS,
    Config,
    ConsistencyConfig,
    ExtractionConfig,
    FoilConfig,
    NetworkConfig,
    NormalizationConfig,
)
from .pipeline import Pipeline
from .store import Store

__version__ = "1.0.0"
__all__ = [
    "DOMAINS",
    "Config",
    "ConsistencyConfig",
    "ExtractionConfig",
    "FoilConfig",
    "NetworkConfig",
    "NormalizationConfig",
    "Pipeline",
    "Store",
    "__version__",
]
