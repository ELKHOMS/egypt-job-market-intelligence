import pandas as pd
import pytest
from sqlalchemy import select

from jobmarket import analytics as A
from jobmarket.db import Job, JobSkill, Skill, session_scope
from jobmarket.ingest import ImportError_, import_frame, import_records, map_columns, read_table, remotive_to_records


def test_map_columns_flexible_names():
    m = map_columns(["Job Title", "Company Name", "Job_Location", "Date Posted", "Salary"])
    assert m == {
        "title": "Job Title",
        "company": "Company Name",
        "location": "Job_Location",
        "posted_date": "Date Posted",
        "salary": "Salary",
    }


def test_import_enriches_and_deduplicates(store, small_df):
    with session_scope(store.Session) as s:
        res = import_frame(s, small_df)
    assert (res.added, res.skipped_duplicates, res.skipped_invalid) == (3, 1, 1)
    with store.Session() as s:
        jobs = A.jobs_frame(s)
        analyst = jobs[jobs["title"] == "Senior Data Analyst"].iloc[0]
        assert analyst["role_family"] == "Data Analyst" and analyst["governorate"] == "Cairo"
        assert analyst["experience_level"] == "Senior" and analyst["salary_monthly_egp"] == 35000
        assert analyst["work_mode"] == "Hybrid"
        eng = jobs[jobs["role_family"] == "Data Engineer"].iloc[0]
        assert pd.isna(eng["salary_monthly_egp"]) and eng["experience_min"] == 3
        skills = set(s.scalars(select(Skill.name)))
        assert {"SQL", "Power BI", "Python", "Spark", "Airflow", "AWS", "Django"} <= skills
    with session_scope(store.Session) as s:  # importing again adds nothing
        assert import_frame(s, small_df).added == 0


def test_import_requires_title(store):
    with session_scope(store.Session) as s, pytest.raises(ImportError_, match="title"):
        import_frame(s, pd.DataFrame({"company": ["x"]}))


def test_read_table_excel_and_arabic_csv(tmp_path):
    df = pd.DataFrame({"title": ["محلل بيانات"], "location": ["القاهرة"]})
    raw = df.to_csv(index=False).encode("cp1256")
    assert read_table(raw, "a.csv")["title"][0] == "محلل بيانات"
    path = tmp_path / "a.xlsx"
    df.to_excel(path, index=False)
    assert read_table(path.read_bytes(), "a.xlsx").shape == (1, 2)


def test_remotive_conversion_filters_locations(store):
    payload = {
        "jobs": [  # hand-written test fixture in the shape of the Remotive API
            {
                "id": 1,
                "title": "Senior Data Analyst",
                "company_name": "X",
                "candidate_required_location": "Worldwide",
                "description": "<p>SQL and <b>Tableau</b></p>",
                "tags": ["python"],
                "publication_date": "2025-05-01T10:00:00",
                "salary": "$4,000 - $5,000",
                "job_type": "full_time",
                "url": "https://remotive.com/x",
            },
            {
                "id": 2,
                "title": "Data Engineer",
                "company_name": "Y",
                "candidate_required_location": "USA only",
                "description": "Spark",
                "tags": [],
                "publication_date": "2025-05-02T10:00:00",
                "url": "https://remotive.com/y",
            },
        ]
    }
    recs = remotive_to_records(payload)
    assert len(recs) == 1 and "<p>" not in recs[0]["description"]
    with session_scope(store.Session) as s:
        res = import_records(s, recs, "remotive", "test")
    assert res.added == 1
    with store.Session() as s:
        jobs = A.jobs_frame(s)
    row = jobs.iloc[0]
    assert row["work_mode"] == "Remote" and row["source"] == "remotive" and not row["is_sample"]
    assert pd.isna(row["salary_monthly_egp"])  # USD salaries are not mixed into EGP figures


def test_sample_loaded_and_flagged(loaded):
    _, jobs, js = loaded
    assert len(jobs) == 2600 and jobs["is_sample"].all() and set(jobs["source"]) == {"sample"}
    assert (jobs["role_family"] == "Other").mean() < 0.05  # the parser recognises almost every title


def test_top_skills_matches_pandas(loaded):
    _, jobs, js = loaded
    ts = A.top_skills(js, len(jobs), n=5)
    expected = js.groupby("skill")["job_id"].nunique().sort_values(ascending=False).head(5) / len(jobs)
    assert list(ts["skill"]) == list(expected.index)
    assert ts["share"].tolist() == pytest.approx(expected.tolist())


def test_role_skill_share_and_lift(loaded):
    _, jobs, js = loaded
    da = A.top_skills(js, 0, role="Data Analyst", n=3)
    n_da = jobs.loc[jobs["role_family"] == "Data Analyst", "id"].nunique()
    sql_da = js[(js["role_family"] == "Data Analyst") & (js["skill"] == "SQL")]["job_id"].nunique()
    assert da.set_index("skill").loc["SQL", "share"] == pytest.approx(sql_da / n_da)
    lift = A.skill_lift(js, jobs, "Data Engineer")
    assert lift.iloc[0]["lift"] > 2 and lift.iloc[0]["skill"] in {
        "Airflow",
        "Spark",
        "Kafka",
        "ETL",
        "dbt",
        "Data Warehousing",
    }


def test_salary_by_role_matches_pandas_and_hides_small_groups(loaded):
    _, jobs, _ = loaded
    sal = A.salary_by(jobs, "role_family").set_index("role_family")
    expected = jobs.dropna(subset=["salary_monthly_egp"]).groupby("role_family")["salary_monthly_egp"].median()
    for role, row in sal.iterrows():
        assert row["median"] == pytest.approx(expected[role])
        assert row["postings_with_salary"] >= A.MIN_SALARY_SAMPLES


def test_rising_skills_detects_generated_trend(loaded):
    _, jobs, js = loaded
    rising = A.rising_skills(js, jobs).set_index("skill")
    assert rising.loc["LLMs", "change_pts"] > 0  # the generator makes LLM demand grow over time


def test_filters_apply_in_sql(loaded):
    st, jobs, _ = loaded
    f = A.Filters(roles=["Data Analyst"], governorates=["Giza"], work_modes=["Hybrid"])
    with st.Session() as s:
        sub = A.jobs_frame(s, f)
    expected = jobs[
        (jobs["role_family"] == "Data Analyst") & (jobs["governorate"] == "Giza") & (jobs["work_mode"] == "Hybrid")
    ]
    assert len(sub) == len(expected) > 0


def test_career_advice(loaded):
    _, jobs, js = loaded
    adv = A.career_advice(js, jobs, ["SQL", "Excel"], "Data Analyst")
    assert 0 < adv.match_score < 1
    assert "SQL" in set(adv.have["skill"]) and "SQL" not in set(adv.missing["skill"])
    assert "Communication" not in set(adv.missing["skill"])  # soft skills are not "skills to learn"
    full = A.career_advice(js, jobs, list(A.top_skills(js, 0, role="Data Analyst", n=40)["skill"]), "Data Analyst")
    assert full.match_score == pytest.approx(1.0)


def test_compare_roles_columns(loaded):
    _, jobs, js = loaded
    comp = A.compare_roles(jobs, js, ["Data Analyst", "Data Engineer"])
    assert list(comp["role"]) == ["Data Analyst", "Data Engineer"]
    assert comp["share_of_market"].sum() < 1


def test_import_wuzzuf_style_columns(store):
    """Files shaped like the Wuzzuf export (Title, Company, City, Country, Type, Level, YearsExp, Skills)."""
    df = pd.DataFrame(
        {
            "Title": ["Data Analyst", "Backend Developer"],
            "Company": ["Acme Egypt", "Nile Soft"],
            "City": ["Cairo", "Giza"],
            "Country": ["Egypt", "Egypt"],
            "Type": ["Full Time", "Full Time"],
            "Level": ["Entry Level", "Experienced"],
            "YearsExp": ["1-3 Yrs of Exp", "3-5 Yrs of Exp"],
            "Skills": ["SQL - Excel - Power BI - Python", "Python - Django - PostgreSQL - Docker"],
        }
    )
    with session_scope(store.Session) as s:
        assert import_frame(s, df).added == 2
    with store.Session() as s:
        jobs = {j.title: j for j in s.scalars(select(Job))}
        skills = {
            title: set(s.scalars(select(Skill.name).join(JobSkill).where(JobSkill.job_id == job.id)))
            for title, job in jobs.items()
        }
        assert jobs["Data Analyst"].experience_min == 1 and jobs["Backend Developer"].experience_min == 3
        assert jobs["Data Analyst"].governorate == "Cairo"
    assert {"SQL", "Excel", "Power BI", "Python"} <= skills["Data Analyst"]
    assert {"Python", "Docker", "PostgreSQL", "Django"} <= skills["Backend Developer"]


def test_import_wuzzuf_job_posts_export_columns(store):
    """The official WUZZUF Job Posts (2014-2016) export: separate salary columns, 'Select' placeholders, bare years."""
    df = pd.DataFrame(
        {
            "id": ["a1", "b2", "c3"],
            "city": ["Ciro", "Alexnadria", "6 th of October city"],
            "job_title": ["Junior Data Analyst", "Senior PHP Developer", "Electrician"],
            "job_category1": ["IT/Software Development", "IT/Software Development", "Engineering"],
            "job_industry1": ["Computer Software", "Select", "Manufacturing"],
            "salary_minimum": [3000, 6000, 0],
            "salary_maximum": [4000, 8000, 0],
            "career_level": ["Entry Level", "Experienced (Non-Manager)", "Experienced (Non-Manager)"],
            "experience_years": ["1-3", "5+", "2"],
            "post_date": ["2015-03-01 10:00:00", "2016-01-20 09:30:00", "2014-07-07 12:00:00"],
            "job_description": ["Analyse sales data.", "Build web apps.", "Maintain machines."],
            "job_requirements": ["SQL, Excel and Power BI", "PHP, Laravel, MySQL", "Electrical diploma"],
            "payment_period": ["Per Month", "Per Month", "Per Month"],
            "currency": ["Egyptian Pound", "Egyptian Pound", "Egyptian Pound"],
        }
    )
    with session_scope(store.Session) as s:
        assert import_frame(s, df).added == 3
    with store.Session() as s:
        jobs = {j.title: j for j in s.scalars(select(Job))}
        analyst, php, elec = jobs["Junior Data Analyst"], jobs["Senior PHP Developer"], jobs["Electrician"]
        assert (analyst.salary_monthly_egp, php.salary_monthly_egp, elec.salary_monthly_egp) == (3500, 7000, None)
        assert (analyst.governorate, php.governorate, elec.governorate) == ("Cairo", "Alexandria", "Giza")
        assert (analyst.experience_min, analyst.experience_max, php.experience_min) == (1, 3, 5)
        assert str(analyst.posted_date) == "2015-03-01"
        assert php.company is None
        a_skills = set(s.scalars(select(Skill.name).join(JobSkill).where(JobSkill.job_id == analyst.id)))
    assert {"SQL", "Excel", "Power BI"} <= a_skills
