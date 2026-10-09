"""Stage 3 — consistency filtering.

Every extracted relationship is scored against ALL relationships produced for
the same response and domain across the bootstrap runs. Four components
(Supplementary S6):

  node frequency   how often this relation's two nodes appear among all node
                   slots in the group
  node jaccard     mean Jaccard overlap of this relation's node set against
                   every other relation in the group
  edge jaccard     frequency of this exact (node_1, label, node_2) triple
  label agreement  among relations over the same unordered node pair, the
                   fraction carrying this relation's label

The composite is their unweighted mean, so it ranges 0-1. A triple is retained
when the composite reaches the threshold (0.50 in the paper). The threshold is
a score cutoff, not a minimum number of extraction runs.

Because the same relation is emitted once per run, the retained rows are then
deduplicated per (response, domain, node_1, node_2), keeping the highest-scoring
instance. `tests/test_reproduce_published.py` pins this against the study
database: it reproduces all 320 published triples and their scores exactly.
"""
from __future__ import annotations

from collections import Counter

import pandas as pd

from .base import Stage, StageResult

STABLE_CSV = "stable_triples_canonical.csv"
SCORES_CSV = "all_relationship_consistency_scores.csv"


def score_group(relationships: list[tuple[str, str, str]]) -> list[dict[str, float]]:
    """Score every relationship in one (response, domain) group.

    `relationships` is a list of (node_1, edge_label, node_2) in a stable order.
    Returns one score dict per input, positionally matched.
    """
    n = len(relationships)
    if n == 0:
        return []

    node_counter: Counter[str] = Counter()
    for a, _label, b in relationships:
        node_counter[a] += 1
        node_counter[b] += 1
    total_slots = n * 2

    out: list[dict[str, float]] = []
    for i, (a, label, b) in enumerate(relationships):
        node_freq = (node_counter[a] + node_counter[b]) / total_slots

        row_entities = {a, b}
        overlaps = [
            len(row_entities & {x, y}) / len(row_entities | {x, y})
            for j, (x, _l, y) in enumerate(relationships)
            if j != i
        ]
        node_jaccard = sum(overlaps) / len(overlaps) if overlaps else 0.0

        edge_jaccard = sum(1 for r in relationships if r == (a, label, b)) / n

        pair = frozenset((a, b))
        same_pair = [r for r in relationships if frozenset((r[0], r[2])) == pair]
        label_agreement = (
            sum(1 for r in same_pair if r[1] == label) / len(same_pair) if same_pair else 0.0
        )

        out.append({
            "node_frequency": round(node_freq, 4),
            "node_jaccard": round(node_jaccard, 4),
            "edge_jaccard": round(edge_jaccard, 4),
            "label_agreement": round(label_agreement, 4),
            "overall_consistency": round(
                (node_freq + node_jaccard + edge_jaccard + label_agreement) / 4, 4
            ),
        })
    return out


class ConsistencyStage(Stage):
    name = "consistency"
    produces = (STABLE_CSV, SCORES_CSV)

    def run(self) -> StageResult:
        rows = self.store.query(
            """SELECT r.relationship_id, r.node_1, r.node_2, r.edge_label,
                      r.edge_context, r.edge_full, r.context_text,
                      run.response_id, run.network_type, run.bootstrap_run
               FROM relationships r
               JOIN runs run ON r.run_id = run.run_id
               WHERE run.status = 'success'
               ORDER BY r.relationship_id"""
        )
        if not rows:
            raise RuntimeError("no successful extractions found; run the extract stage first")

        df = pd.DataFrame([dict(r) for r in rows])
        df["edge_label"] = df["edge_label"].fillna("")

        scored_frames = []
        for _key, group in df.groupby(["response_id", "network_type"], sort=False):
            group = group.sort_values("relationship_id")
            triples = list(zip(group.node_1, group.edge_label, group.node_2))
            scores = pd.DataFrame(score_group(triples), index=group.index)
            scored_frames.append(pd.concat([group, scores], axis=1))
        df = pd.concat(scored_frames).sort_values("relationship_id")
        df.to_csv(self.path(SCORES_CSV), index=False)

        thr = self.config.consistency.threshold
        stable = (
            df[df.overall_consistency >= thr]
            .sort_values(["overall_consistency", "relationship_id"], ascending=[False, True])
            .drop_duplicates(subset=["response_id", "network_type", "node_1", "node_2"])
            .sort_values(["network_type", "response_id", "node_1", "node_2"])
        )
        stable.to_csv(self.path(STABLE_CSV), index=False)

        per_domain = {
            d: {
                "stable_triples": int((stable.network_type == d).sum()),
                "mean_consistency": round(
                    float(df[df.network_type == d].overall_consistency.mean()), 3
                ),
                "median_consistency": round(
                    float(df[df.network_type == d].overall_consistency.median()), 3
                ),
                "retained_mean_consistency": round(
                    float(stable[stable.network_type == d].overall_consistency.mean()), 3
                ),
                "retained_median_consistency": round(
                    float(stable[stable.network_type == d].overall_consistency.median()), 3
                ),
            }
            for d in sorted(df.network_type.unique())
        }
        return StageResult(
            self.name, "ok",
            {
                "threshold": thr,
                "candidates_scored": len(df),
                "above_threshold": int((df.overall_consistency >= thr).sum()),
                "stable_triples": len(stable),
                "per_domain": per_domain,
            },
            [str(self.path(p)) for p in self.produces],
        )
