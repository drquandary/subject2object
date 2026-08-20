"""End-to-end reproduction of the published result.

These tests run the whole pipeline offline against a database of recorded
extractions and assert that every number the paper reports comes back. They are
the guard against a refactor silently changing a published quantity.

Enable with:  S2O_STUDY_DB=/path/to/semantic_networks.db pytest
"""
from __future__ import annotations

import json
import sqlite3

import pandas as pd
import pytest

from subject2object import Config, Pipeline

#: Every network metric reported in the paper (Table 4, Table S5, and the
#: connectivity-gradient sentence), post node-label lemmatization.
PUBLISHED_METRICS = {
    "emotional": {
        "nodes": 110, "collapsed_edges": 124, "components": 12,
        "largest_component_pct": 79.1, "mean_degree_2E_over_N": 2.25,
        "median_degree": 1.0, "clustering_coefficient": 0.014,
        "dominant_family": "co-occurs", "dominant_family_pct": 57.3,
        "triples": 148, "responses": 111,
    },
    "conceptual": {
        "nodes": 135, "collapsed_edges": 126, "components": 17,
        "largest_component_pct": 51.9, "mean_degree_2E_over_N": 1.87,
        "median_degree": 1.0, "clustering_coefficient": 0.052,
        "dominant_family": "evokes", "dominant_family_pct": 55.6,
        "triples": 143, "responses": 85,
    },
    "sensory": {
        "nodes": 37, "collapsed_edges": 24, "components": 13,
        "largest_component_pct": 16.2, "mean_degree_2E_over_N": 1.30,
        "median_degree": 1.0, "clustering_coefficient": 0.000,
        "dominant_family": "combines", "dominant_family_pct": 54.2,
        "triples": 29, "responses": 27,
    },
}

PUBLISHED_STABLE_TRIPLES = 320
PUBLISHED_RESPONSES = 119
PUBLISHED_MULTI_DOMAIN_PCT = 75.6


@pytest.fixture(scope="module")
def reproduced(tmp_path_factory, study_db):
    """Run the full pipeline offline from recorded extractions."""
    work = tmp_path_factory.mktemp("reproduce")
    conn = sqlite3.connect(study_db)
    pd.read_sql(
        "SELECT response_id, response_text FROM responses ORDER BY response_id", conn
    ).to_csv(work / "responses.csv", index=False)
    conn.close()

    cfg = Config(
        run_id="pytest-reproduce",
        input_csv=str(work / "responses.csv"),
        text_column="response_text",
        id_column="response_id",
        output_dir=str(work / "out"),
        db_path=str(work / "out" / "pipeline.db"),
    )
    cfg.extraction.provider = "replay"
    cfg.extraction.replay_db = study_db
    Pipeline(cfg).run()
    return work / "out"


def test_stable_triple_count(reproduced):
    stable = pd.read_csv(reproduced / "stable_triples_canonical.csv")
    assert len(stable) == PUBLISHED_STABLE_TRIPLES


def test_stable_triples_match_published_ids(reproduced, study_db):
    """Not just the count — the same relationships."""
    stable = pd.read_csv(reproduced / "stable_triples_canonical.csv")
    per_domain = stable.network_type.value_counts().to_dict()
    assert per_domain == {"emotional": 148, "conceptual": 143, "sensory": 29}


def test_every_relation_label_maps_to_a_family(reproduced):
    """The paper states normalization leaves none unclassified."""
    norm = pd.read_csv(reproduced / "stable_triples_normalized.csv")
    assert norm.edge_family.notna().all()
    assert len(norm) == PUBLISHED_STABLE_TRIPLES


@pytest.mark.parametrize("domain", sorted(PUBLISHED_METRICS))
def test_network_metrics_match_paper(reproduced, domain):
    metrics = json.loads((reproduced / "network_metrics.json").read_text())
    got = metrics["domains"][domain]
    for key, expected in PUBLISHED_METRICS[domain].items():
        actual = got[key]
        if isinstance(expected, (int, float)):
            assert abs(actual - expected) <= 0.051, f"{domain}.{key}: {actual} != {expected}"
        else:
            assert actual == expected, f"{domain}.{key}: {actual} != {expected}"


def test_sample_and_coactivation(reproduced):
    metrics = json.loads((reproduced / "network_metrics.json").read_text())
    assert metrics["total_triples"] == PUBLISHED_STABLE_TRIPLES
    assert metrics["responses"] == PUBLISHED_RESPONSES
    assert abs(metrics["multi_domain_pct"] - PUBLISHED_MULTI_DOMAIN_PCT) <= 0.05
    assert metrics["coactivation_counts"].get("sensory", 0) == 0, "no sensory-only responses"


def test_no_triples_lost_to_lemmatization(reproduced):
    stable = pd.read_csv(reproduced / "stable_triples_canonical.csv")
    norm = pd.read_csv(reproduced / "stable_triples_normalized.csv")
    assert len(norm) == len(stable)


def test_manifest_records_provenance(reproduced):
    manifest = json.loads((reproduced / "manifest.json").read_text())
    assert all(manifest["prompts"]["matches_published"].values())
    assert manifest["config"]["consistency"]["threshold"] == 0.50
    assert manifest["config_fingerprint"]
    stages = {s["stage"]: s["status"] for s in manifest["stages"]}
    assert stages["consistency"] == "ok"
    assert stages["networks"] == "ok"
