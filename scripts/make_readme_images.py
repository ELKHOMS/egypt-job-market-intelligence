"""Render README charts from the sample database (needs kaleido==0.2.1)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import plotly
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kaleido.scopes.plotly import PlotlyScope  # noqa: E402

from jobmarket import analytics as A  # noqa: E402
from jobmarket.service import Store  # noqa: E402

OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
scope = PlotlyScope(plotlyjs=os.path.join(os.path.dirname(plotly.__file__), "package_data", "plotly.min.js"))
px.defaults.template = "plotly_white"
NOTE = "Synthetic sample data"


def save(fig, name, w=900, h=480):
    fig.add_annotation(
        text=NOTE, xref="paper", yref="paper", x=1, y=1.08, showarrow=False, font=dict(size=11, color="#9a3412")
    )
    (OUT / name).write_bytes(scope.transform(fig.to_plotly_json(), format="png", width=w, height=h, scale=2))
    print("wrote", name)


st = Store(f"sqlite:///{ROOT / 'data' / 'readme.db'}")
with st.Session() as s:
    jobs, js = A.jobs_frame(s), A.job_skills_frame(s)
ts = A.top_skills(js, len(jobs), n=15).sort_values("share")
save(
    px.bar(
        ts,
        x="share",
        y="skill",
        orientation="h",
        color="category",
        title="Most requested skills",
        labels={"share": "Share of postings", "skill": ""},
    ).update_layout(xaxis_tickformat=".0%"),
    "top_skills.png",
    900,
    560,
)
roles = ["Data Analyst", "BI Developer", "Data Scientist", "Data Engineer", "AI Engineer"]
mat = A.skills_by_role_matrix(js, jobs, roles, 14)
save(
    px.imshow(
        mat,
        text_auto=".0%",
        color_continuous_scale="Blues",
        aspect="auto",
        title="Share of each data role's postings asking for the skill",
    ).update_layout(coloraxis_showscale=False),
    "skills_by_role.png",
    900,
    600,
)
sal = A.salary_by(jobs, "role_family")
save(
    px.bar(
        sal,
        x="role_family",
        y="median",
        error_y=sal["p75"] - sal["median"],
        error_y_minus=sal["median"] - sal["p25"],
        title="Median monthly salary by role (EGP, middle 50%)",
        labels={"median": "EGP / month", "role_family": ""},
    ),
    "salary_by_role.png",
    1000,
    480,
)
adv = A.career_advice(js, jobs, ["Python", "SQL", "Excel"], "Data Analyst")
save(
    px.bar(
        adv.missing.sort_values("share"),
        x="share",
        y="skill",
        orientation="h",
        color_discrete_sequence=["#f97316"],
        title="Career advisor: what a Python + SQL + Excel profile should learn for Data Analyst roles",
        labels={"share": "Share of Data Analyst postings", "skill": ""},
    ).update_layout(xaxis_tickformat=".0%"),
    "career_advice.png",
    1000,
    480,
)
(ROOT / "data" / "readme.db").unlink()
