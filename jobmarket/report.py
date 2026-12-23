"""Downloadable market reports (Excel workbook and Markdown summary)."""

from __future__ import annotations

import io
from datetime import datetime

import pandas as pd

from . import analytics as A


def _pct(x: float) -> str:
    return f"{x:.0%}"


def build_excel(jobs: pd.DataFrame, js: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    ov = A.overview(jobs, js)
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame([{k: (str(v) if isinstance(v, pd.Timestamp) else v) for k, v in ov.items()}]).T.rename(
            columns={0: "value"}
        ).to_excel(xw, sheet_name="overview")
        A.role_counts(jobs).to_excel(xw, sheet_name="roles", index=False)
        A.top_skills(js, len(jobs), n=50).to_excel(xw, sheet_name="top_skills", index=False)
        roles = [r for r in A.role_counts(jobs)["role"] if r != "Other"][:8]
        A.skills_by_role_matrix(js, jobs, roles, 25).to_excel(xw, sheet_name="skills_by_role")
        A.salary_by(jobs, "role_family").to_excel(xw, sheet_name="salary_by_role", index=False)
        A.salary_by(jobs, "experience_level").to_excel(xw, sheet_name="salary_by_level", index=False)
        A.distribution(jobs, "governorate").to_excel(xw, sheet_name="locations", index=False)
        A.distribution(jobs, "work_mode").to_excel(xw, sheet_name="work_mode", index=False)
        A.rising_skills(js, jobs).to_excel(xw, sheet_name="rising_skills", index=False)
        A.top_companies(jobs, 30).to_excel(xw, sheet_name="companies", index=False)
        cols = [
            c
            for c in [
                "source",
                "title",
                "role_family",
                "company",
                "city",
                "governorate",
                "work_mode",
                "experience_level",
                "salary_monthly_egp",
                "posted_date",
                "url",
            ]
            if c in jobs.columns
        ]
        jobs[cols].to_excel(xw, sheet_name="postings", index=False)
    return buf.getvalue()


def build_markdown(jobs: pd.DataFrame, js: pd.DataFrame, title: str = "Egypt tech job market report") -> str:
    ov = A.overview(jobs, js)
    if not ov.get("postings"):
        return f"# {title}\n\nNo postings match the selected filters.\n"
    lines = [
        f"# {title}",
        "",
        f"_Generated {datetime.now():%Y-%m-%d}. "
        + (
            "**All figures come from the synthetic sample dataset, not from real postings.**_"
            if ov["sample_share"] == 1
            else f"{ov['sample_share']:.0%} of postings are synthetic sample data._"
        ),
        "",
        "## Overview",
        "",
        f"- Postings: {ov['postings']:,} from {ov['companies']:,} companies"
        + (
            f", {ov['date_min']:%b %Y} to {ov['date_max']:%b %Y}"
            if pd.notna(ov["date_min"]) and pd.notna(ov["date_max"])
            else " (no posting dates in the data)"
        ),
        f"- Remote: {_pct(ov['remote_share'])}, hybrid: {_pct(ov['hybrid_share'])}",
        f"- Salary shown in {_pct(ov['salary_disclosed_share'])} of postings"
        + (f"; median {ov['median_salary_egp']:,.0f} EGP/month" if ov["median_salary_egp"] else ""),
        "",
        "## Most requested skills",
        "",
    ]
    for r in A.top_skills(js, len(jobs), n=10).itertuples():
        lines.append(f"- {r.skill}: {_pct(r.share)} of postings")
    lines += ["", "## Roles", "", "| Role | Postings | Share |", "|---|---|---|"]
    for r in A.role_counts(jobs).head(12).itertuples():
        lines.append(f"| {r.role} | {r.postings:,} | {_pct(r.share)} |")
    sal = A.salary_by(jobs, "role_family")
    if not sal.empty:
        lines += [
            "",
            "## Salary by role (EGP / month, postings that show a salary)",
            "",
            "| Role | Median | Middle 50% | n |",
            "|---|---|---|---|",
        ]
        for r in sal.itertuples():
            lines.append(
                f"| {r.role_family} | {r.median:,.0f} | {r.p25:,.0f} - {r.p75:,.0f} | {r.postings_with_salary} |"
            )
    rising = A.rising_skills(js, jobs).head(5)
    if not rising.empty:
        lines += ["", "## Rising skills (second half vs first half of the period)", ""]
        for r in rising.itertuples():
            lines.append(f"- {r.skill}: {r.share_before:.1%} → {r.share_after:.1%} ({r.change_pts:+.1f} pts)")
    return "\n".join(lines) + "\n"
