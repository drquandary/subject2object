"""Consistency scoring."""
from subject2object.stages.consistency import score_group


def test_identical_relation_in_every_run_scores_high():
    group = [("awe", "co-occurs", "joy")] * 10
    scores = score_group(group)
    assert all(s["overall_consistency"] == 1.0 for s in scores)


def test_singleton_relation_scores_low():
    group = [("awe", "co-occurs", "joy")] + [("pain", "causes", "sadness")] * 9
    scores = score_group(group)
    assert scores[0]["overall_consistency"] < 0.5
    assert scores[1]["overall_consistency"] > 0.5


def test_label_disagreement_lowers_score_but_not_edge_jaccard():
    """Same pair, different labels: the edge recurs, the label does not."""
    group = [("awe", "causes", "joy"), ("awe", "amplifies", "joy")]
    scores = score_group(group)
    assert scores[0]["label_agreement"] == 0.5
    assert scores[0]["edge_jaccard"] == 0.5


def test_empty_group():
    assert score_group([]) == []


def test_composite_is_mean_of_four_components():
    scores = score_group([("a", "r", "b"), ("a", "r", "c")])
    s = scores[0]
    expected = (
        s["node_frequency"] + s["node_jaccard"] + s["edge_jaccard"] + s["label_agreement"]
    ) / 4
    assert abs(s["overall_consistency"] - expected) < 1e-4
