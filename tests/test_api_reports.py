import io

import pandas as pd
import pytest
from conftest import postgres_url
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from jobmarket import api
    from jobmarket.service import Store

    st = Store(f"sqlite:///{tmp_path_factory.mktemp('api') / 'api.db'}")
    api.app.dependency_overrides[api.get_store] = lambda: st
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_health_and_jobs(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["postings"] == 2600
    r = client.get("/jobs", params={"role": "Data Analyst", "size": 5, "page": 2}).json()
    assert r["page"] == 2 and len(r["items"]) == 5 and all(i["role"] == "Data Analyst" for i in r["items"])
    assert client.get("/jobs", params={"q": "flutter"}).json()["total"] > 0


def test_stats_endpoints(client):
    assert client.get("/stats/overview").json()["postings"] == 2600
    skills = client.get("/stats/skills", params={"for_role": "Data Engineer", "n": 5}).json()
    assert len(skills) == 5 and skills[0]["share"] >= skills[-1]["share"]
    assert client.get("/stats/salaries", params={"by": "experience_level"}).status_code == 200
    assert client.get("/stats/salaries", params={"by": "password"}).status_code == 422
    t = client.get("/stats/trends").json()
    assert t["monthly_postings"] and t["rising_skills"]


def test_recommend(client):
    r = client.post("/recommend", json={"skills": ["Python", "SQL"], "target_role": "Data Analyst"})
    assert r.status_code == 200 and 0 < r.json()["match_score"] < 1 and r.json()["advice"]
    assert client.post("/recommend", json={"skills": ["Python"], "target_role": "Astronaut"}).status_code == 404
    assert client.post("/recommend", json={"skills": [], "target_role": "Data Analyst"}).status_code == 422


def test_import_endpoint(client):
    csv = pd.DataFrame({"title": ["Data Analyst"], "company": ["New Co"], "description": ["SQL"]}).to_csv(index=False)
    r = client.post("/import", files={"file": ("jobs.csv", csv, "text/csv")})
    assert r.json()["added"] == 1
    bad = client.post("/import", files={"file": ("jobs.csv", "foo,bar\n1,2", "text/csv")})
    assert bad.status_code == 422
    assert client.get("/jobs", params={"source": "upload"}).json()["total"] == 1


def test_reports(client):
    xlsx = client.get("/report.xlsx")
    book = pd.read_excel(io.BytesIO(xlsx.content), sheet_name=None)
    assert {"overview", "roles", "top_skills", "salary_by_role", "postings"} <= set(book)
    md = client.get("/report.md").text
    assert md.startswith("# Egypt tech job market report") and "synthetic" in md


@pytest.mark.skipif(not postgres_url(), reason="set TEST_POSTGRES_URL to run against PostgreSQL")
def test_postgres_end_to_end():
    from sqlalchemy import text

    from jobmarket import analytics as A
    from jobmarket.db import Base
    from jobmarket.service import Store

    st = Store(postgres_url(), seed_sample=False)
    Base.metadata.drop_all(st.engine)
    st = Store(postgres_url(), seed_sample=True)
    with st.Session() as s:
        jobs, js = A.jobs_frame(s), A.job_skills_frame(s)
        assert s.execute(text("select count(*) from jobs")).scalar() == 2600
    assert len(jobs) == 2600 and not A.top_skills(js, len(jobs)).empty


def test_cli(tmp_path, monkeypatch, capsys):
    from jobmarket.__main__ import main

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'cli.db'}")
    assert main(["stats"]) == 0 and "2,600 postings" in capsys.readouterr().out
    out = tmp_path / "r.xlsx"
    assert main(["report", "--out", str(out)]) == 0 and out.stat().st_size > 1000
    assert main(["import", str(tmp_path / "missing.csv")]) == 2
