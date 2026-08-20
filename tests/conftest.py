import os
from pathlib import Path

import pytest

#: Path to a database of recorded extractions from the published study.
#: Set S2O_STUDY_DB to enable the reproduction tests.
STUDY_DB = os.getenv("S2O_STUDY_DB")


@pytest.fixture(scope="session")
def study_db() -> str:
    if not STUDY_DB or not Path(STUDY_DB).exists():
        pytest.skip("set S2O_STUDY_DB to the study database to run reproduction tests")
    return STUDY_DB


@pytest.fixture
def tmp_config(tmp_path):
    from subject2object import Config

    return Config(
        run_id="test",
        input_csv=str(tmp_path / "in.csv"),
        output_dir=str(tmp_path / "out"),
        db_path=str(tmp_path / "test.db"),
    )
