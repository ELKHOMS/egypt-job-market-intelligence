import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SAMPLE = ROOT / "data" / "sample_jobs_egypt.csv"


@pytest.fixture()
def store(tmp_path):
    from jobmarket.service import Store

    return Store(f"sqlite:///{tmp_path / 'test.db'}", seed_sample=False)


@pytest.fixture(scope="session")
def loaded(tmp_path_factory):
    """A database with the full sample loaded once for the session."""
    from jobmarket import analytics as A
    from jobmarket.service import Store

    st = Store(f"sqlite:///{tmp_path_factory.mktemp('db') / 'sample.db'}", seed_sample=True)
    with st.Session() as s:
        jobs, js = A.jobs_frame(s), A.job_skills_frame(s)
    return st, jobs, js


@pytest.fixture()
def small_df():
    return pd.DataFrame(
        {
            "Job Title": [
                "Senior Data Analyst",
                "Junior Python Developer",
                "Data Engineer",
                "Senior Data Analyst",
                None,
            ],
            "Company": ["A Co", "B Co", "A Co", "A Co", "C Co"],
            "Location": ["Nasr City, Cairo", "Smart Village", "Alexandria", "Nasr City, Cairo", "Cairo"],
            "Description": [
                "5+ years. SQL, Power BI, Excel. Hybrid.",
                "1-2 years. Python, Django, REST APIs. Remote.",
                "3-5 years of experience. Python, Spark, Airflow, AWS.",
                "5+ years. SQL, Power BI, Excel. Hybrid.",
                "x",
            ],
            "Date": ["2025-01-10", "2025-02-01", "2025-03-05", "2025-01-10", "2025-03-01"],
            "Salary": ["30,000 - 40,000 EGP / month", "", "Confidential", "30,000 - 40,000 EGP / month", ""],
        }
    )


def postgres_url():
    return os.environ.get("TEST_POSTGRES_URL")
