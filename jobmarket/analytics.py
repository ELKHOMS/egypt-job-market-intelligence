"""Market analytics. Every function takes a Session plus optional filters and
returns a DataFrame or dict computed from the database.

Filters (``Filters``): sources, role families, governorates, work modes,
experience levels and a date range. ``include_sample`` controls whether the
synthetic sample is part of the numbers; the UI shows which it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from .db import Company, Job, JobSkill, Skill
from .taxonomy import OTHER_ROLE

MIN_SALARY_SAMPLES = 5
NON_TECHNICAL = {
    "Soft skills",
    "Languages",
}  # left out of career advice: every role wants them  # don't report a salary median from fewer postings


@dataclass
class Filters:
    sources: list[str] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)
    governorates: list[str] = field(default_factory=list)
    work_modes: list[str] = field(default_factory=list)
    levels: list[str] = field(default_factory=list)
    date_from: date | None = None
    date_to: date | None = None

    def apply(self, stmt):
        if self.sources:
            stmt = stmt.where(Job.source.in_(self.sources))
        if self.roles:
            stmt = stmt.where(Job.role_family.in_(self.roles))
        if self.governorates:
            stmt = stmt.where(Job.governorate.in_(self.governorates))
        if self.work_modes:
            stmt = stmt.where(Job.work_mode.in_(self.work_modes))
        if self.levels:
            stmt = stmt.where(Job.experience_level.in_(self.levels))
        if self.date_from:
            stmt = stmt.where(Job.posted_date >= self.date_from)
        if self.date_to:
            stmt = stmt.where(Job.posted_date <= self.date_to)
        return stmt


def jobs_frame(session: Session, f: Filters | None = None) -> pd.DataFrame:
    """One row per posting with company name (descriptions excluded)."""
    f = f or Filters()
    stmt = f.apply(
        select(
            Job.id,
            Job.source,
            Job.is_sample,
            Job.title,
            Job.title_normalized,
            Job.role_family,
            Company.name.label("company"),
            Job.city,
            Job.governorate,
            Job.work_mode,
            Job.employment_type,
            Job.experience_min,
            Job.experience_max,
            Job.experience_level,
            Job.salary_min,
            Job.salary_max,
            Job.salary_currency,
            Job.salary_monthly_egp,
            Job.posted_date,
            Job.url,
        ).outerjoin(Company, Job.company_id == Company.id)
    )
    df = pd.DataFrame(session.execute(stmt).mappings().all())
    if df.empty:
        return pd.DataFrame(columns=["id", "source", "role_family", "posted_date"])
    df["posted_date"] = pd.to_datetime(df["posted_date"])
    return df


def job_skills_frame(session: Session, f: Filters | None = None) -> pd.DataFrame:
    """One row per (job, skill)."""
    f = f or Filters()
    stmt = f.apply(
        select(Job.id.label("job_id"), Job.role_family, Job.posted_date, Skill.name.label("skill"), Skill.category)
        .join(JobSkill, JobSkill.job_id == Job.id)
        .join(Skill, Skill.id == JobSkill.skill_id)
    )
    df = pd.DataFrame(session.execute(stmt).mappings().all())
    if df.empty:
        return pd.DataFrame(columns=["job_id", "role_family", "posted_date", "skill", "category"])
    df["posted_date"] = pd.to_datetime(df["posted_date"])
    return df


# ------------------------------------------------------------------ KPIs
def overview(jobs: pd.DataFrame, js: pd.DataFrame) -> dict:
    if jobs.empty:
        return {"postings": 0}
    sal = jobs["salary_monthly_egp"].dropna()
    return {
        "postings": int(len(jobs)),
        "companies": int(jobs["company"].nunique()),
        "roles": int(jobs.loc[jobs["role_family"] != OTHER_ROLE, "role_family"].nunique()),
        "distinct_skills": int(js["skill"].nunique()) if not js.empty else 0,
        "remote_share": float((jobs["work_mode"] == "Remote").mean()),
        "hybrid_share": float((jobs["work_mode"] == "Hybrid").mean()),
        "salary_disclosed_share": float(jobs["salary_monthly_egp"].notna().mean()),
        "median_salary_egp": float(sal.median()) if len(sal) >= MIN_SALARY_SAMPLES else None,
        "date_min": jobs["posted_date"].min(),
        "date_max": jobs["posted_date"].max(),
        "sample_share": float(jobs["is_sample"].mean()),
    }


def role_counts(jobs: pd.DataFrame) -> pd.DataFrame:
    out = jobs["role_family"].value_counts().rename_axis("role").reset_index(name="postings")
    out["share"] = out["postings"] / out["postings"].sum()
    return out


def top_skills(js: pd.DataFrame, jobs_count: int, role: str | None = None, n: int = 20) -> pd.DataFrame:
    """Share of postings that mention each skill (optionally within one role)."""
    data = js if role is None else js[js["role_family"] == role]
    total = jobs_count if role is None else None
    if data.empty:
        return pd.DataFrame(columns=["skill", "category", "postings", "share"])
    if total is None:
        total = data["job_id"].nunique()
    out = (
        data.groupby(["skill", "category"])["job_id"]
        .nunique()
        .reset_index(name="postings")
        .sort_values("postings", ascending=False)
        .head(n)
    )
    out["share"] = out["postings"] / max(total, 1)
    return out.reset_index(drop=True)


def skills_by_role_matrix(js: pd.DataFrame, jobs: pd.DataFrame, roles: list[str], n_skills: int = 15) -> pd.DataFrame:
    """Share of each role's postings asking for each skill (rows: skills, columns: roles)."""
    js = js[js["role_family"].isin(roles)]
    if js.empty:
        return pd.DataFrame()
    per_role = jobs[jobs["role_family"].isin(roles)].groupby("role_family")["id"].nunique()
    counts = js.groupby(["skill", "role_family"])["job_id"].nunique().unstack(fill_value=0)
    share = counts.div(per_role, axis=1).fillna(0)
    top = share.max(axis=1).sort_values(ascending=False).head(n_skills).index
    return share.loc[top, [r for r in roles if r in share.columns]]


def skill_lift(js: pd.DataFrame, jobs: pd.DataFrame, role: str, min_postings: int = 5) -> pd.DataFrame:
    """Which skills are *characteristic* of a role, not just common everywhere.

    lift = share of the role's postings with the skill / share of all
    postings with the skill. Lift 2 means twice as typical for this role.
    """
    n_all = jobs["id"].nunique()
    n_role = jobs.loc[jobs["role_family"] == role, "id"].nunique()
    if not n_role:
        return pd.DataFrame(columns=["skill", "role_share", "overall_share", "lift"])
    all_counts = js.groupby("skill")["job_id"].nunique()
    role_counts_ = js[js["role_family"] == role].groupby("skill")["job_id"].nunique()
    out = pd.DataFrame({"role_postings": role_counts_, "all_postings": all_counts}).dropna()
    out = out[out["role_postings"] >= min_postings]
    out["role_share"] = out["role_postings"] / n_role
    out["overall_share"] = out["all_postings"] / n_all
    out["lift"] = out["role_share"] / out["overall_share"]
    return out.sort_values("lift", ascending=False).reset_index(names="skill")


def co_occurrence(js: pd.DataFrame, skills: list[str]) -> pd.DataFrame:
    """How often each pair of skills appears in the same posting."""
    sub = js[js["skill"].isin(skills)]
    if sub.empty:
        return pd.DataFrame()
    m = pd.crosstab(sub["job_id"], sub["skill"]).clip(upper=1)
    co = m.T @ m
    return co.loc[[s for s in skills if s in co.index], [s for s in skills if s in co.columns]]


def salary_by(jobs: pd.DataFrame, by: str) -> pd.DataFrame:
    """Median and quartiles of monthly EGP salary, only for groups with enough data."""
    sal = jobs.dropna(subset=["salary_monthly_egp"])
    if sal.empty:
        return pd.DataFrame(columns=[by, "postings_with_salary", "median", "p25", "p75"])
    g = sal.groupby(by)["salary_monthly_egp"]
    out = pd.DataFrame(
        {"postings_with_salary": g.size(), "median": g.median(), "p25": g.quantile(0.25), "p75": g.quantile(0.75)}
    ).reset_index()
    out = out[out["postings_with_salary"] >= MIN_SALARY_SAMPLES]
    return out.sort_values("median", ascending=False).reset_index(drop=True)


def distribution(jobs: pd.DataFrame, col: str) -> pd.DataFrame:
    out = jobs[col].fillna("Not specified").value_counts().rename_axis(col).reset_index(name="postings")
    out["share"] = out["postings"] / out["postings"].sum()
    return out


def monthly_postings(jobs: pd.DataFrame, roles: list[str] | None = None) -> pd.DataFrame:
    data = jobs.dropna(subset=["posted_date"])
    if roles:
        data = data[data["role_family"].isin(roles)]
    if data.empty:
        return pd.DataFrame(columns=["month", "role_family", "postings"])
    data = data.assign(month=data["posted_date"].dt.to_period("M").dt.to_timestamp())
    return data.groupby(["month", "role_family"]).size().reset_index(name="postings")


def skill_trend(js: pd.DataFrame, jobs: pd.DataFrame, skills: list[str], freq: str = "Q") -> pd.DataFrame:
    """Share of postings per period that mention each skill."""
    jobs = jobs.dropna(subset=["posted_date"])
    if jobs.empty or js.empty:
        return pd.DataFrame(columns=["period", "skill", "share"])
    per = jobs.assign(period=jobs["posted_date"].dt.to_period(freq).dt.to_timestamp()).groupby("period")["id"].nunique()
    sub = js[js["skill"].isin(skills)].dropna(subset=["posted_date"])
    sub = sub.assign(period=sub["posted_date"].dt.to_period(freq).dt.to_timestamp())
    counts = sub.groupby(["period", "skill"])["job_id"].nunique().reset_index(name="postings")
    counts["share"] = counts["postings"] / counts["period"].map(per)
    return counts


def rising_skills(js: pd.DataFrame, jobs: pd.DataFrame, min_postings: int = 15) -> pd.DataFrame:
    """Compare each skill's share in the latest half of the date range vs the first half."""
    jobs = jobs.dropna(subset=["posted_date"])
    if jobs.empty:
        return pd.DataFrame(columns=["skill", "share_before", "share_after", "change_pts"])
    mid = jobs["posted_date"].min() + (jobs["posted_date"].max() - jobs["posted_date"].min()) / 2
    early_ids = set(jobs.loc[jobs["posted_date"] < mid, "id"])
    late_ids = set(jobs.loc[jobs["posted_date"] >= mid, "id"])
    if not early_ids or not late_ids:
        return pd.DataFrame(columns=["skill", "share_before", "share_after", "change_pts"])
    rows = []
    for skill, grp in js.groupby("skill"):
        ids = set(grp["job_id"])
        if len(ids) < min_postings:
            continue
        before = len(ids & early_ids) / len(early_ids)
        after = len(ids & late_ids) / len(late_ids)
        rows.append(
            {"skill": skill, "share_before": before, "share_after": after, "change_pts": (after - before) * 100}
        )
    if not rows:  # too few postings per skill to compare
        return pd.DataFrame(columns=["skill", "share_before", "share_after", "change_pts"])
    return pd.DataFrame(rows).sort_values("change_pts", ascending=False).reset_index(drop=True)


def top_companies(jobs: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    out = (
        jobs.dropna(subset=["company"])
        .groupby("company")
        .agg(postings=("id", "count"), roles=("role_family", lambda s: ", ".join(s.value_counts().index[:3])))
        .reset_index()
    )
    return out.sort_values("postings", ascending=False).head(n).reset_index(drop=True)


def compare_roles(jobs: pd.DataFrame, js: pd.DataFrame, roles: list[str]) -> pd.DataFrame:
    rows = []
    for r in roles:
        sub = jobs[jobs["role_family"] == r]
        if sub.empty:
            continue
        sal = sub["salary_monthly_egp"].dropna()
        top = top_skills(js, 0, role=r, n=5)
        rows.append(
            {
                "role": r,
                "postings": len(sub),
                "share_of_market": len(sub) / len(jobs),
                "remote_or_hybrid": float(sub["work_mode"].isin(["Remote", "Hybrid"]).mean()),
                "median_salary_egp": float(sal.median()) if len(sal) >= MIN_SALARY_SAMPLES else np.nan,
                "salary_n": int(len(sal)),
                "median_years_asked": float(sub["experience_min"].median())
                if sub["experience_min"].notna().any()
                else np.nan,
                "entry_level_share": float((sub["experience_level"].isin(["Internship / Entry", "Junior"])).mean()),
                "top_skills": ", ".join(top["skill"]),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["role", "postings", "share_of_market", "remote_or_hybrid", "median_salary_egp"])
    return pd.DataFrame(rows).sort_values("postings", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------- career advice
@dataclass
class CareerAdvice:
    role: str
    postings: int
    match_score: float  # share of the role's demand (weighted by skill frequency) that you already cover
    have: pd.DataFrame
    missing: pd.DataFrame
    roles_ranked: pd.DataFrame
    text: list[str]


def career_advice(
    js: pd.DataFrame, jobs: pd.DataFrame, my_skills: list[str], target_role: str, n_core: int = 15
) -> CareerAdvice:
    """Compare a person's skills with what postings for the target role ask for.

    The role's top ``n_core`` skills are weighted by how often they appear.
    Match score = covered weight / total weight. Missing skills are ranked
    by that weight, i.e. by how many postings they would open up.
    """
    mine = {s.lower() for s in my_skills}
    technical = js[~js["category"].isin(NON_TECHNICAL)]

    def score_for(role: str) -> tuple[float, pd.DataFrame]:
        core = top_skills(technical, 0, role=role, n=n_core)
        if core.empty:
            return 0.0, core
        core = core.assign(have=core["skill"].str.lower().isin(mine))
        return float(core.loc[core["have"], "share"].sum() / core["share"].sum()), core

    score, core = score_for(target_role)
    n = int((jobs["role_family"] == target_role).sum())
    ranked = []
    for role in jobs["role_family"].value_counts().index:
        if role == OTHER_ROLE or (jobs["role_family"] == role).sum() < 10:
            continue
        s, _ = score_for(role)
        ranked.append({"role": role, "match_score": s, "postings": int((jobs["role_family"] == role).sum())})
    ranked_df = (
        pd.DataFrame(ranked).sort_values("match_score", ascending=False).reset_index(drop=True)
        if ranked
        else pd.DataFrame(columns=["role", "match_score", "postings"])
    )

    have = core[core["have"]] if not core.empty else core
    missing = core[~core["have"]] if not core.empty else core
    text = []
    if n:
        text.append(
            f"{target_role}: {n:,} postings in the selected data. Your skills cover {score:.0%} of what they ask for."
        )
    if not missing.empty:
        m = missing.iloc[0]
        text.append(f"Learn {m['skill']} next: it appears in {m['share']:.0%} of {target_role} postings.")
        if len(missing) > 1:
            text.append(
                "After that: " + ", ".join(f"{r.skill} ({r.share:.0%})" for r in missing.iloc[1:4].itertuples()) + "."
            )
    if not ranked_df.empty and ranked_df.iloc[0]["role"] != target_role:
        best = ranked_df.iloc[0]
        text.append(f"Your current skills match {best['role']} best ({best['match_score']:.0%}).")
    return CareerAdvice(target_role, n, score, have, missing, ranked_df, text)
