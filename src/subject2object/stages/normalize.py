"""Stage 4 — normalization.

Two operations, both documented in Supplementary S7:

  relation labels  cleaned (lowercase, strip leaked evidence text and trailing
                   preposition) then mapped to a family via a reviewed lookup
  node labels      inflectional variants merged onto their canonical form

Node lemmatization is applied AFTER family mapping and BEFORE graph
construction. It merges labels only; no triple is dropped, though two variants
pointing at the same partner collapse to one distinct edge.
"""
from __future__ import annotations

import re

import pandas as pd

from ..lookups import NODE_LEMMAS, family_lookup
from .base import Stage, StageResult
from .consistency import STABLE_CSV

NORMALIZED_CSV = "stable_triples_normalized.csv"
MAPPING_CSV = "edge_label_mapping.csv"
DISTRIBUTION_CSV = "edge_family_distribution.csv"
LEMMA_CSV = "node_lemma_mapping.csv"

_TRAILING_PREP = re.compile(r"\s+(with|of|to|into|for|from|as|on|in|by)$")


def clean_label(raw: object) -> str:
    """Strip leaked evidence text and a trailing preposition from a raw label."""
    s = str(raw).strip().lower()
    s = re.split(r"\s*[\[:]", s)[0]
    return _TRAILING_PREP.sub("", s.strip()).strip()


class NormalizeStage(Stage):
    name = "normalize"
    produces = (NORMALIZED_CSV, MAPPING_CSV, DISTRIBUTION_CSV)

    def run(self) -> StageResult:
        src = self.path(STABLE_CSV)
        if not src.exists():
            raise FileNotFoundError(f"{src} not found; run the consistency stage first")
        df = pd.read_csv(src)

        # ---- relation families
        lookup = family_lookup()
        df["edge_label_clean"] = df["edge_label"].map(clean_label)
        df["edge_family"] = [
            lookup.get(dom, {}).get(lab)
            for dom, lab in zip(df["network_type"], df["edge_label_clean"])
        ]
        unmapped = df[df.edge_family.isna()]
        if len(unmapped) and self.config.normalization.strict:
            detail = (
                unmapped.groupby(["network_type", "edge_label_clean"]).size().to_dict()
            )
            raise ValueError(
                f"{len(unmapped)} relation labels are not in the lookup table: {detail}. "
                "Add them to lookups.RELATION_FAMILIES, or set normalization.strict=false "
                "to leave them unclassified."
            )

        # ---- node lemmatization
        n_merged = 0
        if self.config.normalization.lemmatize_nodes:
            df["node_1_original"] = df["node_1"]
            df["node_2_original"] = df["node_2"]
            df["node_1"] = df["node_1"].replace(NODE_LEMMAS)
            df["node_2"] = df["node_2"].replace(NODE_LEMMAS)
            n_merged = int(
                (df.node_1 != df.node_1_original).sum() + (df.node_2 != df.node_2_original).sum()
            )
            self_loops = df[df.node_1 == df.node_2]
            if len(self_loops):
                df = df[df.node_1 != df.node_2]
            pd.DataFrame(
                [{"variant": k, "lemma": v} for k, v in sorted(NODE_LEMMAS.items())]
            ).to_csv(self.path(LEMMA_CSV), index=False)

        df.to_csv(self.path(NORMALIZED_CSV), index=False)

        # ---- reports
        mapping = (
            df.groupby(["network_type", "edge_label_clean", "edge_family"], dropna=False)
            .size().reset_index(name="n")
            .rename(columns={"network_type": "domain", "edge_label_clean": "raw_label",
                             "edge_family": "family"})
            .sort_values(["domain", "n"], ascending=[True, False])
        )
        mapping.to_csv(self.path(MAPPING_CSV), index=False)

        dist_rows = []
        for dom, sub in df.groupby("network_type"):
            collapsed = sub.drop_duplicates(subset=["node_1", "node_2"])
            total = len(collapsed)
            for fam, n in collapsed.edge_family.value_counts().items():
                dist_rows.append({"domain": dom, "family": fam, "n": int(n),
                                  "pct": round(100 * n / total, 1)})
        pd.DataFrame(dist_rows).to_csv(self.path(DISTRIBUTION_CSV), index=False)

        return StageResult(
            self.name, "ok",
            {
                "triples": len(df),
                "unmapped_labels": len(unmapped),
                "raw_labels": int(df.edge_label_clean.nunique()),
                "families": int(df.edge_family.nunique()),
                "node_labels_merged": n_merged,
                "lemmatized": self.config.normalization.lemmatize_nodes,
            },
            [str(self.path(p)) for p in self.produces],
        )
