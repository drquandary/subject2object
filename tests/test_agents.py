"""Agent parsing and prompt integrity."""
import pytest

from subject2object.agents import (
    ParseError,
    parse_payload,
    split_edge,
    to_triples,
    unmodified,
    verify_prompts,
)
from subject2object.agents.prompts import PROMPTS, build_message


def test_prompts_match_published():
    """The prompts are the instrument; an edit must be visible."""
    assert unmodified(), verify_prompts()


def test_all_three_domains_present():
    assert set(PROMPTS) == {"emotional", "sensory", "conceptual"}


def test_build_message_contains_passage():
    msg = build_message("emotional", "I felt awe.")
    assert msg.endswith("Passage to analyze:\nI felt awe.")
    assert PROMPTS["emotional"] in msg


def test_build_message_rejects_unknown_domain():
    with pytest.raises(KeyError):
        build_message("olfactory", "text")


@pytest.mark.parametrize("raw", [
    '[{"Context":"c","node_1":"awe","node_2":"joy","edge":"co-occurs"}]',
    '{"Context":"c","node_1":"awe","node_2":"joy","edge":"co-occurs"}',
    '```json\n[{"Context":"c","node_1":"awe","node_2":"joy","edge":"co-occurs"}]\n```',
    'Here you go:\n[{"Context":"c","node_1":"awe","node_2":"joy","edge":"co-occurs"}]',
])
def test_parse_payload_tolerates_observed_shapes(raw):
    """All four shapes occurred in the published run."""
    assert to_triples(parse_payload(raw))[0].node_1 == "awe"


def test_parse_payload_raises_on_garbage():
    with pytest.raises(ParseError):
        parse_payload("I could not find any relationships.")


def test_null_nodes_yield_no_triples():
    """The prompt's documented 'no relation here' signal is not an error."""
    payload = parse_payload('[{"Context":"c","node_1":null,"node_2":null,"edge":null}]')
    assert to_triples(payload) == []


def test_split_edge_separates_label_from_evidence():
    label, evidence, full = split_edge("transforms [sentence 4]: 'it gave me insight'")
    assert label == "transforms"
    assert "sentence 4" in evidence
    assert full.startswith("transforms")


def test_split_edge_keeps_trailing_preposition():
    """Division of labour matches the published pipeline: the raw label is stored
    as the agent produced it ("contrasts with"), and the trailing preposition is
    stripped later by the normalize stage, not here."""
    assert split_edge("contrasts with")[0] == "contrasts with"
    from subject2object.stages.normalize import clean_label
    assert clean_label("contrasts with") == "contrasts"


def test_split_edge_handles_bare_label():
    assert split_edge("amplifies")[0] == "amplifies"


def test_split_edge_handles_none():
    assert split_edge(None) == (None, None, None)
