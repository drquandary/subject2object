"""Stage 6 — network assembly and analysis.

Builds one directed graph per domain from the normalized stable triples and
computes the metrics the paper reports. Two conventions matter and are pinned
here because they are the difference between reproducing a number and merely
getting a similar one:

  collapsed edges  a node pair contributes ONE directed edge however many
                   triples produced it
  mean degree      2E/N over collapsed directed edges (Supplementary S10);
                   the mean number of DISTINCT NEIGHBOURS is also reported,
                   and the two differ

Following the paper, node-level centrality and community partitions are NOT
computed: at this network size they are unstable and would exceed the
resolution of the data.
"""
from __future__ import annotations

import json

import networkx as nx
import numpy as np
import pandas as pd

from .base import Stage, StageResult
from .normalize import NORMALIZED_CSV

METRICS_JSON = "network_metrics.json"
METRICS_CSV = "network_metrics.csv"
NODES_CSV = "node_degrees.csv"


def build_graph(sub: pd.DataFrame) -> nx.DiGraph:
    """One directed edge per distinct node pair; first family label wins."""
    g = nx.DiGraph()
    for _, r in sub.iterrows():
        if not g.has_edge(r.node_1, r.node_2):
            g.add_edge(r.node_1, r.node_2, family=r.edge_family)
    return g


def domain_metrics(g: nx.DiGraph, sub: pd.DataFrame) -> dict:
    u = nx.Graph(g)
    comps = sorted(nx.connected_components(u), key=len, reverse=True)
    degs = [u.degree(n) for n in u]
    collapsed = sub.drop_duplicates(subset=["node_1", "node_2"])
    fam = collapsed.edge_family.value_counts(normalize=True).mul(100).round(1)
    return {
        "nodes": g.number_of_nodes(),
        "collapsed_edges": g.number_of_edges(),
        "components": len(comps),
        "largest_component_pct": round(100 * len(comps[0]) / g.number_of_nodes(), 1) if comps else 0.0,
        "mean_degree_2E_over_N": round(2 * g.number_of_edges() / g.number_of_nodes(), 2),
        "mean_distinct_neighbours": round(2 * u.number_of_edges() / g.number_of_nodes(), 2),
        "median_degree": float(np.median(degs)),
        "degree_1_pct": round(100 * sum(1 for d in degs if d == 1) / g.number_of_nodes(), 1),
        "clustering_coefficient": round(nx.average_clustering(u), 3),
        "dominant_family": fam.index[0] if len(fam) else None,
        "dominant_family_pct": float(fam.iloc[0]) if len(fam) else None,
        "n_families": int(collapsed.edge_family.nunique()),
        "triples": len(sub),
        "responses": int(sub.response_id.nunique()),
    }


def bootstrap_top_nodes(
    sub: pd.DataFrame, n_resamples: int = 2000, seed: int = 42, top_k: int = 3
) -> dict[str, float]:
    """Resample responses; report how often each node stays in the top-k by relation count.

    Resampling is over RESPONSES, not triples: the unit of independence is the
    visitor, so resampling triples would understate the uncertainty.
    """
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(sub.response_id.unique()))
    counts: dict[str, int] = {}
    for _ in range(n_resamples):
        draw = rng.choice(ids, size=len(ids), replace=True)
        tally: dict[str, int] = {}
        for rid in draw:
            rows = sub[sub.response_id == rid]
            for n in list(rows.node_1) + list(rows.node_2):
                tally[n] = tally.get(n, 0) + 1
        for n in sorted(tally, key=lambda x: -tally[x])[:top_k]:
            counts[n] = counts.get(n, 0) + 1
    return {n: round(c / n_resamples, 3) for n, c in
            sorted(counts.items(), key=lambda kv: -kv[1])[:10]}


class NetworkStage(Stage):
    name = "networks"
    produces = (METRICS_JSON, METRICS_CSV, NODES_CSV)

    def run(self) -> StageResult:
        src = self.path(NORMALIZED_CSV)
        if not src.exists():
            raise FileNotFoundError(f"{src} not found; run the normalize stage first")
        df = pd.read_csv(src)
        cfg = self.config.networks

        metrics, node_rows = {}, []
        for dom, sub in df.groupby("network_type"):
            g = build_graph(sub)
            metrics[dom] = domain_metrics(g, sub)
            for n in g.nodes():
                node_rows.append({
                    "domain": dom, "node": n,
                    "in_degree": g.in_degree(n), "out_degree": g.out_degree(n),
                    "total_degree": g.in_degree(n) + g.out_degree(n),
                    "responses": int(sub[(sub.node_1 == n) | (sub.node_2 == n)].response_id.nunique()),
                })

        # co-activation profile across domains
        profiles = df.groupby("response_id").network_type.apply(frozenset)
        coactivation = {
            " + ".join(sorted(p)): int(n) for p, n in profiles.value_counts().items()
        }
        n_resp = int(df.response_id.nunique())
        summary = {
            "total_triples": len(df),
            "responses": n_resp,
            "multi_domain_pct": round(100 * (profiles.apply(len) > 1).mean(), 1),
            "coactivation_counts": coactivation,
            "domains": metrics,
        }

        if "emotional" in df.network_type.values:
            summary["bootstrap_top_nodes_emotional"] = bootstrap_top_nodes(
                df[df.network_type == "emotional"],
                n_resamples=cfg.bootstrap_resamples, seed=cfg.seed,
            )

        self.path(METRICS_JSON).write_text(json.dumps(summary, indent=2))
        pd.DataFrame(metrics).T.rename_axis("domain").reset_index().to_csv(
            self.path(METRICS_CSV), index=False
        )
        pd.DataFrame(node_rows).sort_values(
            ["domain", "total_degree"], ascending=[True, False]
        ).to_csv(self.path(NODES_CSV), index=False)

        return StageResult(
            self.name, "ok",
            {d: {k: m[k] for k in ("nodes", "collapsed_edges", "components",
                                   "largest_component_pct", "mean_degree_2E_over_N")}
             for d, m in metrics.items()},
            [str(self.path(p)) for p in self.produces],
        )
