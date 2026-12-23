from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(scope="module")
def at(tmp_path_factory):
    import os

    os.environ["DATABASE_URL"] = f"sqlite:///{tmp_path_factory.mktemp('app') / 'app.db'}"
    app = AppTest.from_file(APP, default_timeout=180)
    app.run()
    yield app
    os.environ.pop("DATABASE_URL", None)


def test_app_renders_with_sample(at):
    assert not at.exception
    assert len(at.tabs) == 8
    assert any("synthetic sample data" in m.value for m in at.markdown)


def test_filter_and_advisor(at):
    at.multiselect[1].set_value(["Data Analyst"]).run()  # roles filter
    assert not at.exception
    assert any("Match with" in m.value for m in at.markdown)
