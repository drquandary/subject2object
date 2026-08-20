"""Stage 5 — foil generation.

Builds matched decoys for the human validation study. A foil replaces one
element of a real triple with a substitute whose embedding cosine similarity to
the original sits near a target band (0.30 in the paper).

The band is a deliberate choice: much closer foils (0.6-0.7) test fine-grained
lexical fidelity and introduce a near-synonym confound, so moderate foils test
whether extracted relations track reported content rather than whether the
model's exact word is uniquely correct (Supplementary S8).

Human validation itself is outside this pipeline. This stage produces the survey
items; `validate` consumes rater judgments if they exist.
"""
from __future__ import annotations

import random

import numpy as np
import pandas as pd

from .base import Stage, StageResult
from .normalize import NORMALIZED_CSV

FOILS_CSV = "validation_items.csv"


def load_embeddings(path: str, vocab: set[str] | None = None) -> dict[str, np.ndarray]:
    """Load GloVe-format vectors, optionally restricted to a vocabulary."""
    vectors: dict[str, np.ndarray] = {}
    with open(path, encoding="utf8") as fh:
        for line in fh:
            parts = line.rstrip().split(" ")
            word = parts[0]
            if vocab is not None and word not in vocab:
                continue
            vectors[word] = np.asarray(parts[1:], dtype=np.float32)
    return vectors


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else 0.0


def phrase_vector(phrase: str, vectors: dict[str, np.ndarray]) -> np.ndarray | None:
    """Mean of the vectors of a phrase's in-vocabulary tokens."""
    toks = [t for t in phrase.lower().split() if t in vectors]
    return np.mean([vectors[t] for t in toks], axis=0) if toks else None


class FoilStage(Stage):
    name = "foils"
    produces = (FOILS_CSV,)

    def run(self) -> StageResult:
        src = self.path(NORMALIZED_CSV)
        if not src.exists():
            raise FileNotFoundError(f"{src} not found; run the normalize stage first")
        df = pd.read_csv(src)
        cfg = self.config.foils

        if not cfg.embeddings_path:
            return StageResult(
                self.name, "skipped",
                {
                    "reason": "foils.embeddings_path is not set",
                    "note": (
                        "Foil generation needs GloVe 6B 300d vectors, which the study "
                        "does not redistribute. Download glove.6B.300d.txt and set "
                        "foils.embeddings_path. This stage only feeds the human "
                        "validation study; stages 1-4 and 6 run without it."
                    ),
                },
            )

        rng = random.Random(cfg.seed)
        pool = sorted(set(df.node_1) | set(df.node_2))
        vocab = {t for phrase in pool for t in str(phrase).lower().split()}
        vectors = load_embeddings(cfg.embeddings_path, vocab)
        cache = {p: phrase_vector(str(p), vectors) for p in pool}

        lo = cfg.target_similarity - cfg.similarity_tolerance
        hi = cfg.target_similarity + cfg.similarity_tolerance

        items, unmatched = [], 0
        for _, row in df.iterrows():
            base = cache.get(row.node_2)
            if base is None:
                unmatched += 1
                continue
            scored = [
                (cand, cosine(base, vec))
                for cand, vec in cache.items()
                if vec is not None and cand not in (row.node_1, row.node_2)
            ]
            band = [c for c, s in scored if lo <= s <= hi]
            if not band:
                # nearest to target when the band is empty
                band = [min(scored, key=lambda cs: abs(cs[1] - cfg.target_similarity))[0]]
            for _ in range(cfg.foils_per_real):
                decoy = rng.choice(band)
                sim = cosine(base, cache[decoy])
                items.append({
                    "response_id": row.response_id,
                    "network_type": row.network_type,
                    "item_type": "real",
                    "node_1": row.node_1, "node_2": row.node_2,
                    "edge_family": row.edge_family, "cosine_to_real": 1.0,
                    "context_text": row.context_text,
                })
                items.append({
                    "response_id": row.response_id,
                    "network_type": row.network_type,
                    "item_type": "foil",
                    "node_1": row.node_1, "node_2": decoy,
                    "edge_family": row.edge_family, "cosine_to_real": round(sim, 4),
                    "context_text": row.context_text,
                })

        out = pd.DataFrame(items)
        out.to_csv(self.path(FOILS_CSV), index=False)
        foils = out[out.item_type == "foil"]
        return StageResult(
            self.name, "ok",
            {
                "items": len(out),
                "real": int((out.item_type == "real").sum()),
                "foils": len(foils),
                "mean_cosine": round(float(foils.cosine_to_real.mean()), 3) if len(foils) else None,
                "target_band": [round(lo, 2), round(hi, 2)],
                "skipped_no_vector": unmatched,
            },
            [str(self.path(FOILS_CSV))],
        )
