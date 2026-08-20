#!/usr/bin/env python3
"""Run the full pipeline with no API key and no data.

A stub provider returns hand-written extractions with deliberate run-to-run
variation, so the consistency filter has something real to do. This exercises
every stage end to end in about a second — useful for checking an install, and
as the smallest complete example of how the pieces fit together.

    python examples/synthetic_demo.py
"""
from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path

import pandas as pd

from subject2object import Config, Pipeline
from subject2object.agents.providers import Completion

RESPONSES = [
    "The painting filled me with awe, and that awe turned into a quiet sadness.",
    "Bright golds against the dark background; the contrast held my attention.",
    "It reminded me of my grandmother's house and I felt a rush of nostalgia.",
    "I was curious about the story behind it, which kept me looking longer.",
    "Nothing much.",
]

TRIPLES = {
    "emotional": [("awe", "transforms", "sadness"), ("curiosity", "causes", "engagement")],
    "sensory": [("gold", "contrasts", "dark")],
    "conceptual": [("painting", "evokes", "nostalgia"), ("story", "evokes", "curiosity")],
}


class StubProvider:
    """Returns plausible extractions with run-to-run variation."""

    name = "stub"
    base_url = None

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def complete(self, prompt: str, *, model, max_tokens, temperature) -> Completion:
        domain = next((d for d in TRIPLES if f"extract {d}" in prompt.lower()), None)
        if domain is None:
            domain = "emotional" if "emotional" in prompt[:400].lower() else (
                "sensory" if "sensory" in prompt[:400].lower() else "conceptual"
            )
        if "Nothing much." in prompt:
            payload = [{"Context": "Nothing much.", "node_1": None, "node_2": None, "edge": None}]
        else:
            payload = []
            for n1, edge, n2 in TRIPLES[domain]:
                # a stable relation most of the time, plus occasional noise
                if self.rng.random() < 0.8:
                    payload.append({"Context": "ctx", "node_1": n1,
                                    "node_2": n2, "edge": f"{edge} [sentence 1]: 'x'"})
                if self.rng.random() < 0.15:
                    payload.append({"Context": "ctx", "node_1": n1,
                                    "node_2": f"noise{self.rng.randint(1, 9)}",
                                    "edge": "co-occurs"})
            if not payload:
                payload = [{"Context": "ctx", "node_1": None, "node_2": None, "edge": None}]
        return Completion(text=json.dumps(payload))


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="s2o_demo_"))
    csv = work / "responses.csv"
    pd.DataFrame({"response_id": range(len(RESPONSES)), "response_text": RESPONSES}).to_csv(
        csv, index=False
    )

    cfg = Config(
        run_id="synthetic_demo",
        input_csv=str(csv),
        text_column="response_text",
        id_column="response_id",
        output_dir=str(work / "out"),
    )
    cfg.extraction.bootstrap_runs = 10
    cfg.extraction.max_concurrent = 4
    cfg.normalization.strict = False  # the stub invents labels outside the lookup

    # Inject the stub in place of a real model provider.
    import subject2object.stages.extract as extract_mod

    extract_mod.build_provider = lambda *a, **k: StubProvider(seed=7)

    print(f"workspace: {work}\n")
    Pipeline(cfg).run()

    metrics = json.loads((Path(cfg.output_dir) / "network_metrics.json").read_text())
    print("\nnetworks built:")
    for domain, m in metrics["domains"].items():
        print(f"  {domain:11s} {m['nodes']:3d} nodes  {m['collapsed_edges']:3d} edges  "
              f"dominant: {m['dominant_family']}")
    print(f"\noutputs in {cfg.output_dir}")


if __name__ == "__main__":
    main()
