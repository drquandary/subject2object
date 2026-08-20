"""Pipeline mechanics: resume, stage selection, provenance."""
import pandas as pd
import pytest

from subject2object import Config, Pipeline
from subject2object.stages import IngestStage
from subject2object.store import Store


@pytest.fixture
def seeded(tmp_config):
    pd.DataFrame({
        "response_id": [0, 1, 2],
        "response_text": ["I felt awe and joy.", "The colors were bright and warm.", ""],
    }).to_csv(tmp_config.input_csv, index=False)
    return tmp_config


def test_ingest_skips_empty_rows(seeded):
    store = Store(seeded.db_path)
    result = IngestStage(seeded, store).execute()
    assert result.detail["responses_stored"] == 2
    assert result.detail["skipped_empty"] == 1


def test_ingest_is_idempotent(seeded):
    store = Store(seeded.db_path)
    IngestStage(seeded, store).execute()
    second = IngestStage(seeded, store).execute()
    assert second.status == "skipped"


def test_text_column_autodetect_picks_longest(tmp_config):
    pd.DataFrame({
        "code": ["a", "b"],
        "response_text": ["a much longer free text answer here", "another long answer"],
    }).to_csv(tmp_config.input_csv, index=False)
    store = Store(tmp_config.db_path)
    result = IngestStage(tmp_config, store).execute()
    assert result.detail["text_column"] == "response_text"


def test_bad_text_column_raises(tmp_config):
    pd.DataFrame({"x": ["a"]}).to_csv(tmp_config.input_csv, index=False)
    tmp_config.text_column = "nope"
    with pytest.raises(KeyError):
        IngestStage(tmp_config, Store(tmp_config.db_path)).execute()


def test_unknown_stage_name_rejected(seeded):
    with pytest.raises(KeyError):
        Pipeline(seeded).run(only=["nonexistent"])


def test_config_fingerprint_tracks_science_not_paths():
    a = Config(output_dir="/tmp/a")
    b = Config(output_dir="/tmp/b")
    assert a.fingerprint() == b.fingerprint()
    c = Config()
    c.consistency.threshold = 0.75
    assert c.fingerprint() != a.fingerprint()


def test_temperature_zero_warns(seeded):
    """Deterministic sampling defeats the bootstrap the method depends on."""
    seeded.extraction.temperature = 0
    seeded.extraction.provider = "replay"
    seeded.extraction.replay_db = seeded.db_path
    store = Store(seeded.db_path)
    IngestStage(seeded, store).execute()
    from subject2object.stages import ExtractStage
    with pytest.warns(UserWarning, match="consistency filter"):
        ExtractStage(seeded, store).execute()
