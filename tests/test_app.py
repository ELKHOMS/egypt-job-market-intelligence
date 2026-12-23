from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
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


SMALL_SETS = {
    # a handful of dated remote postings, like a first Remotive fetch
    "few_dated": pd.DataFrame(
        {
            "title": ["Data Analyst", "Full-Stack Developer", "ML Engineer", "Data Scientist", "BI Analyst"],
            "company": ["A", "B", "C", "D", "E"],
            "location": ["Remote"] * 5,
            "posted_date": ["2026-12-01", "2026-12-05", "2026-12-10", "2026-12-15", "2026-12-18"],
            "description": ["SQL, Excel", "React, Node.js", "Python, PyTorch", "Python, SQL", "Power BI, DAX"],
        }
    ),
    # postings with no dates at all, like the Wuzzuf Jobs in Egypt file
    "undated": pd.DataFrame(
        {
            "Title": ["Data Analyst", "Backend Developer", "Accountant"],
            "Company": ["A", "B", "C"],
            "City": ["Cairo", "Giza", "Alexandria"],
            "YearsExp": ["1-3 Yrs of Exp", "3-5 Yrs of Exp", "0-3 Yrs of Exp"],
            "Skills": ["SQL - Excel", "Python - Django", "Accounting - Excel"],
        }
    ),
}


@pytest.mark.parametrize("name", sorted(SMALL_SETS))
def test_app_with_a_few_real_postings(tmp_path, name):
    """Every tab must render when the selected source has only a few postings (the default after an import)."""
    import os

    from jobmarket.db import session_scope
    from jobmarket.ingest import import_frame
    from jobmarket.service import Store

    url = f"sqlite:///{tmp_path / 'few.db'}"
    store = Store(url, seed_sample=True)
    with session_scope(store.Session) as s:
        import_frame(s, SMALL_SETS[name])
    os.environ["DATABASE_URL"] = url
    st.cache_resource.clear()  # the app caches its database connection; start fresh for this database
    st.cache_data.clear()
    try:
        app = AppTest.from_file(APP, default_timeout=180)
        app.run()
        assert not app.exception, app.exception
        assert len(app.tabs) == 8
    finally:
        os.environ.pop("DATABASE_URL", None)
